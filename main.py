import argparse
import torch

from src.distinguisher import Distinguisher
from src.slurm import init_distributed_mode
from src.utils import bool_flag, initialize_exp, fix_randomness, build_secret, get_cluster_name
from src.model import build_model
from src.trainer import Trainer


def get_scratch_parser(args=None):
    parser = argparse.ArgumentParser(description="", add_help=False)
    parser.add_argument("--Q", type=int, default=842779)
    parser.add_argument("--N", type=int, default=256)

    parser.add_argument("--S", type=int, default=-1, help="small set size for repeated examples")
    parser.add_argument("--mu", type=float, default=1.0, help="sample (mu) times more the small set than the large set")
    parser.add_argument("--reduced", type=bool_flag, default=True)
    parser.add_argument("--secret_seed", type=int, default=0)
    parser.add_argument("--secret_type", type=str, default="binary")
    parser.add_argument("--s1_repetition", type=float, default=0.0, help="percentage of s1 data on the training")
    parser.add_argument("--s1_budget", type=int, default=0, help="distinct s1 samples")
    parser.add_argument("--data_budget", type=int, default=0, help="distinct samples for the real seret")
    parser.add_argument(
        "--s1_folder", type=str, default="/private/home/albealfa/lwe_arit/datasets" if get_cluster_name() == "fair" else "/home/albealfa/datasets"
    )
    parser.add_argument("--data_folder", type=str, default=None)
    parser.add_argument("--data_subfolder", type=str, default=None)
    parser.add_argument("--sigma", type=float, default=3, help="sigma for verify the secret")
    parser.add_argument("--hamming_weight", type=int, default=6)
    parser.add_argument("--hamming_weight_cruel", type=int, default=None)
    parser.add_argument("--add_cool_cruel_embedding", type=bool_flag, default=True)
    parser.add_argument("--b_type", type=str, default="b", help="choose between b, b_no_cool, b_no_error, b_no_cool_no_error")

    parser.add_argument("--test_size", type=int, default=1000)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--batch_size_eval", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--steps_per_epoch", type=int, default=10_000)
    parser.add_argument("--repetitions", type=int, default=None)

    parser.add_argument("--amp", type=bool_flag, default=True, help="Use AMP wrapper")
    parser.add_argument("--loss_type", type=str, default="custom2;0.0", help="if you want to setup a custom loss, you should try with `custom;eps`")
    parser.add_argument("--variance_penalty", type=float, default=0.0)
    parser.add_argument("--lr", type=float, default=0.0001)
    parser.add_argument("--weight_decay", type=float, default=0.1)
    parser.add_argument("--scheduler", type=bool_flag, default=True)
    parser.add_argument("--clip_grad_norm", type=float, default=5, help="Clip gradients norm (0 to disable)")
    parser.add_argument("--model_seed", type=int, default=1337)
    parser.add_argument("--data_order_seed", type=int, default=1337)

    parser.add_argument("--emb_input", type=str, default="angular")
    parser.add_argument("--backbone", type=str, default="transformer")
    parser.add_argument("--hidden_dim", type=int, default=256)
    parser.add_argument("--n_enc_heads", type=int, default=4)
    parser.add_argument("--n_enc_layers", type=int, default=4)
    parser.add_argument("--attention_dropout", type=float, default=0.0)
    parser.add_argument("--mlp_dropout", type=float, default=0.0)
    parser.add_argument("--pooling", type=bool_flag, default=True)
    parser.add_argument("--regularize", type=bool_flag, default=False)

    parser.add_argument("--wandb", type=bool_flag, default=True)
    parser.add_argument("--logging_saving", type=bool_flag, default=True)
    parser.add_argument("--log_every", type=int, default=200)

    return parser


def main(params):
    if params.S == -1:
        params.S = params.data_budget
    params.p = 1 / (1.0 / params.mu * (params.data_budget - params.S) / params.S + 1)
    init_distributed_mode(params)
    params.model_seed = params.model_seed + params.rank
    if not params.reduced:
        assert params.epochs is None
        assert (params.data_budget * params.repetitions) % (params.batch_size * params.steps_per_epoch) == 0
        params.epochs = (params.data_budget * params.repetitions) // (params.batch_size * params.steps_per_epoch)
    fix_randomness(params)
    build_secret(params)
    logger = initialize_exp(params)
    assert torch.cuda.is_available()

    models = build_model(params)
    trainer = Trainer(models, params)
    secret_recovery = Distinguisher(params, trainer)

    for epoch in range(trainer.epoch, params.epochs):
        logger.info(f"============ Starting epoch {epoch} ============")
        trainer.train_epoch()
        if trainer.keep_doing:
            secret_recovery.run_all_evals(trainer.epoch)
            trainer.end_epoch()
