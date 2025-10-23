# docs and experiment results can be found at https://docs.cleanrl.dev/rl-algorithms/ppo/#ppopy
import argparse
import collections
import json
import random
import re
import os
import time

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
from torch.distributions.categorical import Categorical
from torch.distributions.normal import Normal
from torch.utils.tensorboard import SummaryWriter
import shutil
import yaml

from environment import make as make_env


def add_args(parser):
    parser.add_argument("--exp-name", type=str, default=os.path.basename(__file__)[: -len(".py")],
                        help="the name of this experiment")
    parser.add_argument("--run-name", type=str, default=None,
                        help="the name of this run")
    parser.add_argument("--seed", type=int, default=1,
                        help="seed of the experiment")
    parser.add_argument("--torch-deterministic", type=bool, default=True, action=argparse.BooleanOptionalAction,
                        help="if toggled, `torch.backends.cudnn.deterministic=False`")
    parser.add_argument("--cuda", type=bool, default=True, action=argparse.BooleanOptionalAction,
                        help="if toggled, cuda will be enabled by default")
    parser.add_argument("--track", type=bool, default=True, action=argparse.BooleanOptionalAction,
                        help="if toggled, this experiment will be tracked with Weights and Biases")
    parser.add_argument("--wandb-project-name", type=str, default="grpo2",
                        help="the wandb's project name")
    parser.add_argument("--wandb-entity", type=str, default="bryanoliveira",
                        help="the entity (team) of wandb's project")
    parser.add_argument("--capture-video", type=bool, default=False, action=argparse.BooleanOptionalAction,
                        help="whether to capture videos of the agent performances (check out `videos` folder)")
    parser.add_argument("--num-checkpoints", type=int, default=10,
                        help="the number of checkpoints to save, set to 0 to disable")
    parser.add_argument("--checkpoint-every", type=int, default=0,
                        help="the number of env steps between checkpoints, set to 0 to disable")
    parser.add_argument("--checkpoint-load-path", type=str, default=None,
                        help="the path to the checkpoint to load")
    parser.add_argument("--log-every", type=int, default=0,
                        help="the number of env steps between detailed stat logging, set to 0 to log every iteration")
    parser.add_argument("--checkpoint-param-filters", type=str, default=None,
                        help="the filter to load checkpoint parameters")
    parser.add_argument("-o", "--overwrite", type=bool, default=False, action=argparse.BooleanOptionalAction,
                        help="whether to overwrite the run directory if it already exists")

    # Algorithm specific arguments
    parser.add_argument("--env-id", type=str, default="CartPole-v1",
                        help="the id of the environment")
    parser.add_argument("--env-configs", type=str, default=None,
                        help="the configs of the environment")
    parser.add_argument("--total-timesteps", type=int, default=1100000,
                        help="total timesteps of the experiments")
    parser.add_argument("--learning-rate", type=float, default=2.5e-4,
                        help="the learning rate of the optimizer")
    parser.add_argument("--num-envs", type=int, default=8,
                        help="the number of parallel game environments")
    parser.add_argument("--num-steps", type=int, default=128,
                        help="the number of steps to run in each environment per policy rollout")
    parser.add_argument("--anneal-lr", type=bool, default=True, action=argparse.BooleanOptionalAction,
                        help="Toggle learning rate annealing for policy and value networks")
    parser.add_argument("--gamma", type=float, default=0.99,
                        help="the discount factor gamma")
    parser.add_argument("--gae-lambda", type=float, default=0.95,
                        help="the lambda for the general advantage estimation")
    parser.add_argument("--num-minibatches", type=int, default=1,
                        help="the number of mini-batches")
    parser.add_argument("--update-epochs", type=int, default=4,
                        help="the K epochs to update the policy")
    parser.add_argument("--norm-adv", type=bool, default=False, action=argparse.BooleanOptionalAction,
                        help="Toggles advantages normalization within the minibatch")
    parser.add_argument("--clip-coef", type=float, default=0.2,
                        help="the surrogate clipping coefficient")
    parser.add_argument("--clip-vloss", type=bool, default=True, action=argparse.BooleanOptionalAction,
                        help="Toggles whether or not to use a clipped loss for the value function, as per the paper.")
    parser.add_argument("--ent-coef", type=float, default=0.01,
                        help="coefficient of the entropy")
    parser.add_argument("--vf-coef", type=float, default=0.5,
                        help="coefficient of the value function")
    parser.add_argument("--max-grad-norm", type=float, default=0.5,
                        help="the maximum norm for the gradient clipping")
    parser.add_argument("--target-kl", type=float, default=None,
                        help="the target KL divergence threshold")

    # Return and baseline control
    parser.add_argument("--use-value-fn", type=bool, default=True, action=argparse.BooleanOptionalAction,
                        help="Toggle using value function and its loss for baseline and training")
    parser.add_argument("--return-type", type=str, default="gae",
                        choices=["gae", "td", "mc"],
                        help="How to compute returns/advantages: gae (GAE with num_steps), td (n-step TD where n=num_steps), or mc (Monte Carlo with num_steps=0)")
    parser.add_argument("--baseline-type", type=str, default="value",
                        choices=["value", "constant", "uniform", "stats", "batch_mean", "ema", "same_seed_mean"],
                        help="Baseline used to center advantages (ignored when --return-type=gae)")
    parser.add_argument("--scale-adv-batch", type=bool, default=False, action=argparse.BooleanOptionalAction,
                        help="Toggle using batch std for advantage scaling")
    parser.add_argument("--baseline-constant", type=float, default=None,
                        help="Constant baseline when --baseline-type=constant")
    parser.add_argument("--baseline-uniform-low", type=float, default=None,
                        help="Low bound for --baseline-type=uniform; if unset tries env.reward_range or falls back to -1")
    parser.add_argument("--baseline-uniform-high", type=float, default=None,
                        help="High bound for --baseline-type=uniform; if unset tries env.reward_range or falls back to 1")
    parser.add_argument("--baseline-ema-beta", type=float, default=0.9,
                        help="EMA beta for --baseline-type=ema (Adam-style bias correction)")
    parser.add_argument("--num-groups", type=int, default=0,
                        help="number of groups to use")

    # to be filled in runtime
    parser.add_argument("--batch-size", type=int, default=0,
                        help="the batch size (computed in runtime)")
    parser.add_argument("--minibatch-size", type=int, default=0,
                        help="the mini-batch size (computed in runtime)")
    parser.add_argument("--num-iterations", type=int, default=0,
                        help="the number of iterations (computed in runtime)")


def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.constant_(layer.bias, bias_const)
    return layer


class Agent(nn.Module):
    def __init__(self, envs):
        super().__init__()
        if isinstance(envs.single_action_space, gym.spaces.Box):
            action_dim = np.prod(envs.single_action_space.shape)
            self.actor_logstd = nn.Parameter(torch.zeros(1, action_dim))
        else:
            action_dim = envs.single_action_space.n

        self.critic = nn.Sequential(
            layer_init(nn.Linear(np.array(envs.single_observation_space.shape).prod(), 64)),
            nn.Tanh(),
            layer_init(nn.Linear(64, 64)),
            nn.Tanh(),
            layer_init(nn.Linear(64, 1), std=1.0),
        )
        self.actor = nn.Sequential(
            layer_init(nn.Linear(np.array(envs.single_observation_space.shape).prod(), 64)),
            nn.Tanh(),
            layer_init(nn.Linear(64, 64)),
            nn.Tanh(),
            layer_init(nn.Linear(64, action_dim), std=0.01),
        )

    def get_value(self, x):
        return self.critic(x)

    def get_action_and_value(self, x, action=None):
        logits = self.actor(x)
        if hasattr(self, "actor_logstd"):
            action_logstd = self.actor_logstd.expand_as(logits)
            action_std = torch.exp(action_logstd)
            probs = Normal(logits, action_std)
        else:
            probs = Categorical(logits=logits)

        if action is None:
            action = probs.sample()

        if hasattr(self, "actor_logstd"):
            logprob = probs.log_prob(action).sum(1)
            entropy = probs.entropy().sum(1)
        else:
            logprob = probs.log_prob(action.long())
            entropy = probs.entropy()

        return action, logprob, entropy, self.critic(x)


checkpoint_counter = 0
def save_checkpoint(run_name, global_step, iteration, **objects):
    global checkpoint_counter
    checkpoint_path = f"runs/{run_name}/checkpoint_{checkpoint_counter}.pth"
    save_dict = {"global_step": global_step, "iteration": iteration}
    for key, obj in objects.items():
        save_dict[key] = obj.state_dict()
    torch.save(save_dict, checkpoint_path)
    print(f"Checkpoint saved at {checkpoint_path}")
    checkpoint_counter += 1


def load_checkpoint(checkpoint_path, param_filters=None, device=None, **objects):
    print(f"\nLoading checkpoint from {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    filtered_any = False
    if not param_filters:
        param_filters = {}
    for key, module in objects.items():
        if key not in checkpoint:
            raise KeyError(
                f"Checkpoint does not contain required key '{key}'. "
                f"Available keys: {list(checkpoint.keys())}. "
                f"This may indicate checkpoint corruption or version mismatch."
            )
        module_state_dict = checkpoint[key]
        if param_filters.get(key):
            filtered_any = True
            print("Checkpoint params: ", checkpoint[key].keys())
            print("Unloading params not matching: ", param_filters[key])
            regex = re.compile(param_filters[key])
            filtered_state_dict = {k: v for k, v in module.state_dict().items() if not regex.match(k)}
            print("Unloaded params: ", filtered_state_dict.keys())
            module_state_dict.update(filtered_state_dict)
        module.load_state_dict(module_state_dict)

    if filtered_any:
        return 0, 0
    else:
        return checkpoint['global_step'], checkpoint['iteration']


def log_stats(infos, writer, global_step, return_deque, length_deque):
    if "final_info" in infos:
        for info in infos["final_info"]:
            if info and "episode" in info:
                writer.add_scalar("charts/episodic_return", info["episode"]["r"], global_step)
                writer.add_scalar("charts/episodic_length", info["episode"]["l"], global_step)
                return_deque.extend(info["episode"]["r"])
                length_deque.extend(info["episode"]["l"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(conflict_handler='resolve')
    add_args(parser)
    args = parser.parse_args()

    # ========== CONFIGURATION VALIDATION ==========
    # This script supports 3 main modes based on return_type:
    #
    # 1. GAE (Generalized Advantage Estimation) - Standard PPO
    #    --return-type gae --num-steps N (where N > 0)
    #    --baseline-type is IGNORED (GAE computes advantages directly)
    #    Uses: GAE with lambda for advantage estimation, N-step rollouts
    #    Example: --return-type gae --num-steps 128
    #
    # 2. TD-n (Temporal Difference with n-step returns) - PPO/GRPO variant
    #    --return-type td --num-steps N (where N > 0)
    #    --baseline-type determines how advantages are centered (value, constant, uniform, stats, batch_mean, ema, same_seed_mean)
    #    Uses: n-step TD returns (where n=num_steps), then subtracts baseline
    #    Example: --return-type td --num-steps 128 --baseline-type value
    #    Example: --return-type td --num-steps 5 --baseline-type same_seed_mean --num-groups 4
    #
    # 3. MC (Monte Carlo) - GRPO with full episode returns
    #    --return-type mc --num-steps 0
    #    --baseline-type determines how advantages are centered (value, constant, uniform, stats, batch_mean, ema, same_seed_mean)
    #    Uses: Full episode returns, then subtracts baseline
    #    Example: --return-type mc --num-steps 0 --baseline-type batch_mean
    #    Example: --return-type mc --num-steps 0 --baseline-type same_seed_mean --num-groups 4
    #
    # Additional baseline requirements:
    # - same_seed_mean requires --num-groups > 0
    # - constant requires --baseline-constant to be set
    # - uniform uses --baseline-uniform-low and --baseline-uniform-high (auto-inferred from env if not set)
    # - ema uses --baseline-ema-beta (default 0.9)

    # Validate return_type and num_steps configuration
    if args.return_type == "gae":
        assert args.num_steps > 0, \
            "GAE requires num_steps > 0. Use --num-steps N where N > 0."
    elif args.return_type == "td":
        assert args.num_steps > 0, \
            "TD requires num_steps > 0 (num_steps is used as n in TD-n). Use --num-steps N where N > 0."
    elif args.return_type == "mc":
        if args.num_steps != 0:
            print("WARNING: Using num_steps != 0 with --return-type mc. Monte Carlo requires num_steps = 0 (full episodes) for correctness.")
    
    # Validate baseline-specific requirements
    if args.baseline_type == "same_seed_mean":
        assert args.num_groups > 0, \
            "same_seed_mean baseline requires --num-groups > 0 to define environment groups."
        assert args.num_envs % args.num_groups == 0, \
            f"num_envs ({args.num_envs}) must be divisible by num_groups ({args.num_groups}) for same_seed_mean baseline."
    
    if args.baseline_type == "constant":
        assert args.baseline_constant is not None, \
            "constant baseline requires --baseline-constant to be set."
    
    # Validate value function usage
    if (args.return_type == "gae" or args.baseline_type in ("value", "td")) and not args.use_value_fn:
        print(f"WARNING: --baseline-type {args.baseline_type} is set but --use-value-fn is False. The value function won't be trained.")

    # Batch/iteration sizing
    if args.num_steps > 0:
        args.batch_size = int(args.num_envs * args.num_steps)
        args.minibatch_size = int(max(1, args.batch_size // args.num_minibatches))
        args.num_iterations = max(1, args.total_timesteps // max(1, args.batch_size))
        assert args.batch_size >= args.num_minibatches, \
            f"batch_size ({args.batch_size}) must be >= num_minibatches ({args.num_minibatches}). Increase num_steps or num_envs, or decrease num_minibatches."
    else:
        # Episode mode: dynamic batch size per iteration, stop by total timesteps
        args.batch_size = 0
        args.minibatch_size = 0
        args.num_iterations = max(1, args.total_timesteps)

    if args.num_checkpoints > 0:
        args.checkpoint_every = args.total_timesteps // args.num_checkpoints
        print(f"Setting checkpoint every {args.checkpoint_every} steps")
    args.checkpoint_param_filters = json.loads(args.checkpoint_param_filters) if args.checkpoint_param_filters else {}

    if args.run_name:
        run_name = args.run_name
        args.exp_name = "__".join(args.run_name.split("__")[:-1])
    else:
        run_name = f"{args.exp_name}__{args.env_id.replace('/', '_').replace('-', '_').lower()}__{args.seed}"

    if os.path.exists(f"runs/{run_name}/config.yaml"):
        if args.overwrite:
            print(f"Run directory {run_name} already exists. Overwriting.")
            shutil.rmtree(f"runs/{run_name}")
        else:
            print(f"Run directory {run_name} already exists. Exiting.")
            exit(0)

    if args.track:
        import wandb

        # Try to find the wandb run by name
        api = wandb.Api()
        runs = api.runs(f"{args.wandb_entity}/{args.wandb_project_name}", filters={"display_name": run_name})
        if runs:
            print(f"Wandb run {run_name} already exists, skipping")
            exit(0)

        wandb.init(
            project=args.wandb_project_name,
            entity=args.wandb_entity,
            sync_tensorboard=True,
            config=vars(args),
            name=run_name,
            group=args.exp_name,
            monitor_gym=True,
            save_code=True,
        )
    writer = SummaryWriter(f"runs/{run_name}")
    writer.add_text(
        "hyperparameters",
        "|param|value|\n|-|-|\n%s" % ("\n".join([f"|{key}|{value}|" for key, value in vars(args).items()])),
    )
    logdir = f"runs/{run_name}"
    print(f"Logging to {logdir}")
    os.makedirs(logdir, exist_ok=True)
    with open(f"{logdir}/config.yaml", "w", encoding="utf-8") as f:
        yaml.dump(vars(args), f)
    print("Configs:")
    print(json.dumps(dict(sorted(vars(args).items())), indent=2))

    # TRY NOT TO MODIFY: seeding
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = args.torch_deterministic

    if torch.backends.mps.is_available() and args.cuda:
        device = torch.device("mps")
    elif torch.cuda.is_available() and args.cuda:
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    print(f"Using device: {device}")

    # env setup
    args.env_configs = json.loads(args.env_configs) if args.env_configs else {}
    envs = gym.vector.SyncVectorEnv(
        [make_env(args.env_id, i, args.capture_video, run_name, args.env_configs, args.gamma) for i in range(args.num_envs)],
    )
    if args.num_groups > 0:
        env_groups = [list(range(args.num_envs))[i::args.num_groups] for i in range(args.num_groups)]
        print(f"Env Groups: {env_groups}")

    agent = Agent(envs).to(device)
    dtype = next(agent.parameters()).dtype
    optimizer = optim.Adam(agent.parameters(), lr=args.learning_rate, eps=1e-5)

    # Baseline helpers
    # EMA state for baseline_type=ema (Adam-style bias correction)
    ema_m = 0.0
    ema_t = 0
    # Uniform baseline bounds
    if args.baseline_uniform_low is None or args.baseline_uniform_high is None:
        try:
            rlow, rhigh = envs.envs[0].reward_range
            if np.isfinite(rlow) and np.isfinite(rhigh):
                if args.baseline_uniform_low is None:
                    args.baseline_uniform_low = float(rlow)
                if args.baseline_uniform_high is None:
                    args.baseline_uniform_high = float(rhigh)
        except (AttributeError, TypeError, ValueError) as e:
            print(f"Warning: Could not get reward_range from environment: {e}")
            print("Using default values for baseline_uniform bounds")
    if args.baseline_uniform_low is None:
        args.baseline_uniform_low = -1.0
    if args.baseline_uniform_high is None:
        args.baseline_uniform_high = 1.0

    # ALGO Logic: Storage setup (only used when num_steps>0)
    if args.num_steps > 0:
        obs = torch.zeros((args.num_steps, args.num_envs) + envs.single_observation_space.shape).to(device)
        actions = torch.zeros((args.num_steps, args.num_envs) + envs.single_action_space.shape).to(device)
        logprobs = torch.zeros((args.num_steps, args.num_envs)).to(device)
        rewards = torch.zeros((args.num_steps, args.num_envs)).to(device)
        dones = torch.zeros((args.num_steps, args.num_envs)).to(device)
        values = torch.zeros((args.num_steps, args.num_envs)).to(device)

    # TRY NOT TO MODIFY: start the game
    global_step = 0
    start_time = time.time()
    next_obs, _ = envs.reset(seed=args.seed)
    next_obs = torch.tensor(next_obs).to(device)
    next_done = torch.zeros(args.num_envs).to(device)
    next_checkpoint = 0
    next_log = 0
    return_deque = collections.deque(maxlen=args.num_envs)
    length_deque = collections.deque(maxlen=args.num_envs)

    print(f"Starting training for {args.num_iterations} iterations")
    print(agent)
    print(f"Device: {next(agent.parameters()).device}")

    if args.checkpoint_load_path:
        prev_global_step, prev_iterations = load_checkpoint(
            args.checkpoint_load_path,
            args.checkpoint_param_filters,
            device,
            agent=agent,
            optimizer=optimizer,
        )
        print(f"Loaded checkpoint at step {prev_global_step}, iteration {prev_iterations}")
        writer.add_text(
            "resume",
            f"|param|value|\n|-|-|\n|global_step|{prev_global_step}|\n|iteration|{prev_iterations}|",
        )

    pbar = tqdm(range(args.total_timesteps), desc="Global Steps", dynamic_ncols=True)
    for iteration in range(1, args.num_iterations + 1):
        if args.checkpoint_every > 0 and global_step >= next_checkpoint:
            next_checkpoint = global_step + args.checkpoint_every
            save_checkpoint(run_name, global_step, iteration, agent=agent, optimizer=optimizer)

        # Annealing the rate if instructed to do so.
        if args.anneal_lr:
            frac = 1.0 - (iteration - 1.0) / args.num_iterations
            lrnow = frac * args.learning_rate
            optimizer.param_groups[0]["lr"] = lrnow

        # ===== TRAINING LOOP STAGES =====
        # Stage 1: Data Collection (rollout or episode)
        # Stage 2: Return Calculation (GAE, TD-n, or MC)
        # Stage 3: Baseline & Advantage Calculation (if not GAE)
        # Stage 4: Policy & Value Network Updates
        
        # ===== STAGE 1: DATA COLLECTION =====
        t_collection_start = time.perf_counter()
        if args.num_steps > 0:
            # Fixed rollout data collection
            for step in range(args.num_steps):
                global_step += args.num_envs
                obs[step] = next_obs
                dones[step] = next_done

                # ALGO LOGIC: action logic
                with torch.no_grad():
                    action, logprob, _, value = agent.get_action_and_value(next_obs)
                    values[step] = value.flatten()
                actions[step] = action
                logprobs[step] = logprob

                # TRY NOT TO MODIFY: execute the game and log data.
                next_obs_np, reward, terminations, truncations, infos = envs.step(action.cpu().numpy())
                next_done = np.logical_or(terminations, truncations)
                rewards[step] = torch.tensor(reward, dtype=dtype).to(device).view(-1)
                next_obs, next_done = torch.tensor(next_obs_np, dtype=dtype).to(device), torch.tensor(next_done, dtype=dtype).to(device)

                log_stats(infos, writer, global_step, return_deque, length_deque)

            # Flatten the batch for fixed rollouts
            b_obs = obs.reshape((-1,) + envs.single_observation_space.shape)
            b_logprobs = logprobs.reshape(-1)
            b_actions = actions.reshape((-1,) + envs.single_action_space.shape)
            b_values = values.reshape(-1)
            b_rewards = rewards.reshape(-1)
            per_env_rewards_list = [b_rewards[i*args.num_steps:(i+1)*args.num_steps] for i in range(args.num_envs)]
        else:
            # Episode mode: collect one full episode from each env (no bootstrapping)
            if args.baseline_type == "same_seed_mean":
                group_seeds = [random.randint(0, 2**31 - 1) for _ in range(args.num_groups)]
                for group_idx, env_idxs in enumerate(env_groups):
                    for env_idx in env_idxs:
                        _obs, _ = envs.envs[env_idx].reset(seed=group_seeds[group_idx])
                        next_obs[env_idx] = torch.tensor(_obs).to(device)
            else:
                next_obs, _ = envs.reset()
                next_obs = torch.tensor(next_obs).to(device)

            # We collect per env first so indexes match between obs, actions, and returns across episodes
            per_env_obs = [[] for _ in range(args.num_envs)]
            per_env_actions = [[] for _ in range(args.num_envs)]
            per_env_logprobs = [[] for _ in range(args.num_envs)]
            per_env_rewards = [[] for _ in range(args.num_envs)]
            per_env_values = [[] for _ in range(args.num_envs)]
            finished = torch.zeros(args.num_envs, dtype=torch.bool, device=device)

            while not bool(finished.all()):
                # Count only steps from envs still collecting
                global_step += int((~finished).sum().item())
                with torch.no_grad():
                    action, logprob, _, value = agent.get_action_and_value(next_obs)
                next_obs_np, reward, terminations, truncations, infos = envs.step(action.cpu().numpy())
                done = np.logical_or(terminations, truncations)
                reward_t = torch.tensor(reward, dtype=dtype, device=device).view(-1)

                # Record for envs still collecting
                for i in range(args.num_envs):
                    if not bool(finished[i]):
                        per_env_obs[i].append(next_obs[i].detach())
                        per_env_actions[i].append(action[i].detach())
                        per_env_logprobs[i].append(logprob[i].detach())
                        per_env_rewards[i].append(reward_t[i].detach())
                        per_env_values[i].append(value.flatten()[i].detach())
                        if bool(done[i]):
                            finished[i] = True

                log_stats(infos, writer, global_step, return_deque, length_deque)
                next_obs = torch.tensor(next_obs_np, dtype=dtype, device=device)

            # Build tensors for episode mode
            b_obs_list = []
            b_actions_list = []
            b_logprobs_list = []
            b_values_list = []
            per_env_rewards_list = []  # Keep raw rewards for return calculation
            per_env_values_list = []   # Keep values for TD-n in episode mode

            for i in range(args.num_envs):
                b_obs_list.extend(per_env_obs[i])
                b_actions_list.extend(per_env_actions[i])
                b_logprobs_list.extend(per_env_logprobs[i])
                b_values_list.extend(per_env_values[i])
                per_env_rewards_list.append([float(r) for r in per_env_rewards[i]])
                per_env_values_list.append([float(v) for v in per_env_values[i]])

            b_obs = torch.stack(b_obs_list, dim=0)
            b_actions = torch.stack(b_actions_list, dim=0)
            b_logprobs = torch.stack(b_logprobs_list, dim=0)
            b_values = torch.stack(b_values_list, dim=0)

        t_collection_end = time.perf_counter()
        
        # ===== STAGE 2: RETURN CALCULATION =====
        t_preprocessing_start = time.perf_counter()
        b_returns_list = []
        per_env_returns = []

        if args.return_type == "gae":
            with torch.no_grad():
                next_value = agent.get_value(next_obs).reshape(1, -1)
                advantages = torch.zeros_like(rewards).to(device)
                lastgaelam = 0
                for t in reversed(range(args.num_steps)):
                    if t == args.num_steps - 1:
                        nextnonterminal = 1.0 - next_done
                        nextvalues = next_value
                    else:
                        nextnonterminal = 1.0 - dones[t + 1]
                        nextvalues = values[t + 1]
                    delta = rewards[t] + args.gamma * nextvalues * nextnonterminal - values[t]
                    advantages[t] = lastgaelam = delta + args.gamma * args.gae_lambda * nextnonterminal * lastgaelam
                b_returns = (advantages + values).reshape(-1)
                b_advantages = advantages.reshape(-1)

            # Populate helpers for consistency
            for env_idx in range(args.num_envs):
                env_rets = (advantages[:, env_idx] + values[:, env_idx]).detach().cpu().numpy().tolist()
                per_env_returns.append(env_rets)
                b_returns_list.extend(env_rets)

        elif args.return_type == "td":
            # TD-n where n = num_steps
            # This computes n-step returns with bootstrapping from the value function
            with torch.no_grad():
                next_value = agent.get_value(next_obs).reshape(1, -1)
            rewards_np = rewards.detach().cpu().numpy()
            values_np = values.detach().cpu().numpy()
            dones_np = dones.detach().cpu().numpy()
            next_done_np = next_done.detach().cpu().numpy()
            next_value_np = next_value.detach().cpu().numpy()[0]
            
            for env_idx in range(args.num_envs):
                env_returns = []
                for t in range(args.num_steps):
                    G = 0.0
                    gamma_pow = 1.0
                    # Sum rewards from t to num_steps-1
                    for k in range(args.num_steps - t):
                        t_k = t + k
                        r_tk = float(rewards_np[t_k][env_idx])
                        G += gamma_pow * r_tk
                        gamma_pow *= args.gamma
                        if dones_np[t_k][env_idx]:
                            break
                    else:
                        # If we didn't break (no done), add bootstrap value
                        next_v = float(next_value_np[env_idx])
                        nonterm = float(1.0 - next_done_np[env_idx])
                        G += gamma_pow * nonterm * next_v
                    env_returns.append(G)
                per_env_returns.append(env_returns)
                b_returns_list.extend(env_returns)
            b_returns = torch.tensor(b_returns_list, dtype=dtype, device=device)

        else:  # Monte Carlo Returns
            for env_rewards in per_env_rewards_list:
                R = 0.0
                env_returns = []
                for r in reversed(env_rewards):
                    R = float(r) + args.gamma * R
                    env_returns.append(R)
                env_returns.reverse()
                per_env_returns.append(env_returns)
                b_returns_list.extend(env_returns)
            b_returns = torch.tensor(b_returns_list, dtype=dtype, device=device)

        # ===== STAGE 3: BASELINE CALCULATION (UNIFIED) =====
        if args.return_type == "gae":
            # GAE already computed advantages above
            pass
        elif args.baseline_type == "value" and args.use_value_fn:
            baseline_vals = b_values
            b_advantages = b_returns - baseline_vals
        elif args.baseline_type == "constant":
            baseline_vals = torch.full_like(b_returns, float(args.baseline_constant))
            b_advantages = b_returns - baseline_vals
        elif args.baseline_type == "uniform":
            sampled = random.uniform(float(args.baseline_uniform_low), float(args.baseline_uniform_high))
            baseline_vals = torch.full_like(b_returns, float(sampled))
            b_advantages = b_returns - baseline_vals
        elif args.baseline_type == "stats":
            mean_ret = float(np.mean(b_returns_list))
            std_ret = float(np.std(b_returns_list))
            baseline_vals = torch.normal(
                mean=torch.full_like(b_returns, mean_ret),
                std=torch.full_like(b_returns, std_ret)
            )
            b_advantages = b_returns - baseline_vals
        elif args.baseline_type == "batch_mean":
            mean_ret = float(np.mean(b_returns_list))
            baseline_vals = torch.full_like(b_returns, float(mean_ret))
            b_advantages = b_returns - baseline_vals
        elif args.baseline_type == "ema":
            batch_mean = float(np.mean(b_returns_list))
            ema_t += 1
            beta = float(args.baseline_ema_beta)
            ema_m = beta * ema_m + (1.0 - beta) * batch_mean
            corrected = ema_m / (1.0 - (beta ** ema_t))
            baseline_vals = torch.full_like(b_returns, float(corrected))
            b_advantages = b_returns - baseline_vals
        elif args.baseline_type == "same_seed_mean":
            # Calculate mean over steps for each env in a group, then mean over the group
            env_baseline = {}
            for group_idx, env_idxs in enumerate(env_groups):
                env_means = [np.mean(per_env_returns[env_idx]) for env_idx in env_idxs]
                group_baseline = float(np.mean(env_means))
                for env_idx in env_idxs:
                    env_baseline[env_idx] = group_baseline
            
            baseline_vals = []
            for env_idx in range(args.num_envs):
                baseline_vals.extend([env_baseline[env_idx]] * len(per_env_returns[env_idx]))
            
            baseline_vals = torch.tensor(baseline_vals, dtype=dtype, device=device)
            b_advantages = b_returns - baseline_vals
        else:  # no baseline (REINFORCE with clip & ratio)
            b_advantages = b_returns

        # Final batch setup
        batch_size = b_obs.shape[0]
        minibatch_size = int(max(1, batch_size // args.num_minibatches))
        
        # # Data validation: Check for NaN/Inf values that indicate bugs
        # assert torch.isfinite(b_obs).all(), "NaN or Inf detected in observations"
        # assert torch.isfinite(b_actions).all(), "NaN or Inf detected in actions"
        # assert torch.isfinite(b_logprobs).all(), "NaN or Inf detected in log probabilities"
        # assert torch.isfinite(b_returns).all(), "NaN or Inf detected in returns"
        # assert torch.isfinite(b_advantages).all(), "NaN or Inf detected in advantages"
        # if args.use_value_fn:
        #     assert torch.isfinite(b_values).all(), "NaN or Inf detected in values"
        
        # # Data validation: Check shapes are consistent
        # assert b_obs.shape[0] == batch_size, f"Observation batch size mismatch: {b_obs.shape[0]} != {batch_size}"
        # assert b_actions.shape[0] == batch_size, f"Action batch size mismatch: {b_actions.shape[0]} != {batch_size}"
        # assert b_logprobs.shape[0] == batch_size, f"Logprob batch size mismatch: {b_logprobs.shape[0]} != {batch_size}"
        # assert b_returns.shape[0] == batch_size, f"Returns batch size mismatch: {b_returns.shape[0]} != {batch_size}"
        # assert b_advantages.shape[0] == batch_size, f"Advantages batch size mismatch: {b_advantages.shape[0]} != {batch_size}"

        if args.scale_adv_batch:
            b_advantages /= (b_advantages.std() + 1e-8)

        t_preprocessing_end = time.perf_counter()

        # ===== STAGE 4: TRAINING =====
        t_update_start = time.perf_counter()
        # Optimizing the policy and value network
        b_inds = np.arange(batch_size)
        clipfracs = []
        grad_norms = []
        policy_ratios = []
        for epoch in range(args.update_epochs):
            np.random.shuffle(b_inds)
            for start in range(0, batch_size, minibatch_size):
                end = start + minibatch_size
                mb_inds = b_inds[start:end]

                _, newlogprob, entropy, newvalue = agent.get_action_and_value(b_obs[mb_inds], b_actions[mb_inds])
                logratio = newlogprob - b_logprobs[mb_inds]
                ratio = logratio.exp()

                with torch.no_grad():
                    # calculate approx_kl http://joschu.net/blog/kl-approx.html
                    old_approx_kl = (-logratio).mean()
                    approx_kl = ((ratio - 1) - logratio).mean()
                    clipfracs += [((ratio - 1.0).abs() > args.clip_coef).float().mean().item()]
                    policy_ratios.append(ratio.mean().item())

                mb_advantages = b_advantages[mb_inds]
                if args.norm_adv:
                    mb_advantages = (mb_advantages - mb_advantages.mean()) / (mb_advantages.std() + 1e-8)

                # Policy loss
                pg_loss1 = -mb_advantages * ratio
                pg_loss2 = -mb_advantages * torch.clamp(ratio, 1 - args.clip_coef, 1 + args.clip_coef)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                # Value loss
                newvalue = newvalue.view(-1)
                if args.use_value_fn:
                    if args.clip_vloss:
                        v_loss_unclipped = (newvalue - b_returns[mb_inds]) ** 2
                        v_clipped = b_values[mb_inds] + torch.clamp(
                            newvalue - b_values[mb_inds],
                            -args.clip_coef,
                            args.clip_coef,
                        )
                        v_loss_clipped = (v_clipped - b_returns[mb_inds]) ** 2
                        v_loss_max = torch.max(v_loss_unclipped, v_loss_clipped)
                        v_loss = 0.5 * v_loss_max.mean()
                    else:
                        v_loss = 0.5 * ((newvalue - b_returns[mb_inds]) ** 2).mean()
                else:
                    v_loss = torch.tensor(0.0, dtype=dtype, device=device)

                entropy_loss = entropy.mean()
                loss = pg_loss - args.ent_coef * entropy_loss + v_loss * args.vf_coef

                optimizer.zero_grad()
                loss.backward()
                grad_norm = nn.utils.clip_grad_norm_(agent.parameters(), args.max_grad_norm)
                grad_norms.append(grad_norm.item())
                optimizer.step()

            if args.target_kl is not None and approx_kl > args.target_kl:
                break

        t_update_end = time.perf_counter()

        # Calculate timing metrics
        time_collection = t_collection_end - t_collection_start
        time_preprocessing = t_preprocessing_end - t_preprocessing_start
        time_update = t_update_end - t_update_start

        # Explained variance (only meaningful when using value baseline)
        if args.use_value_fn and (args.num_steps > 0 or args.baseline_type == "value"):
            y_pred, y_true = b_values.detach().cpu().numpy(), b_returns.detach().cpu().numpy()
            var_y = np.var(y_true)
            explained_var = np.nan if var_y == 0 else 1 - np.var(y_true - y_pred) / var_y
        else:
            explained_var = np.nan

        # TRY NOT TO MODIFY: record rewards for plotting purposes
        if args.log_every == 0 or global_step >= next_log:
            if args.log_every > 0:
                next_log = global_step + args.log_every
            
            with torch.no_grad():
                # Charts and losses
                writer.add_scalar("charts/learning_rate", optimizer.param_groups[0]["lr"], global_step)
                writer.add_scalar("charts/updates", iteration, global_step)
                writer.add_scalar("charts/SPS", int(global_step / (time.time() - start_time)), global_step)
                writer.add_scalar("losses/value_loss", v_loss.item(), global_step)
                writer.add_scalar("losses/policy_loss", pg_loss.item(), global_step)
                writer.add_scalar("losses/entropy", entropy_loss.item(), global_step)
                writer.add_scalar("losses/old_approx_kl", old_approx_kl.item(), global_step)
                writer.add_scalar("losses/approx_kl", approx_kl.item(), global_step)
                writer.add_scalar("losses/clipfrac", np.mean(clipfracs), global_step)
                writer.add_scalar("losses/explained_variance", explained_var, global_step)
                
                # Timing metrics
                writer.add_scalar("time/collection", time_collection, global_step)
                writer.add_scalar("time/preprocessing", time_preprocessing, global_step)
                writer.add_scalar("time/update", time_update, global_step)
                writer.add_scalar("time/total_iteration", time_collection + time_preprocessing + time_update, global_step)
                
                # Reward statistics
                if args.num_steps > 0:
                    rewards_flat = rewards.flatten()
                    writer.add_scalar("stats/rewards_mean", rewards_flat.mean().item(), global_step)
                    writer.add_scalar("stats/rewards_std", rewards_flat.std().item(), global_step)
                    writer.add_scalar("stats/rewards_min", rewards_flat.min().item(), global_step)
                    writer.add_scalar("stats/rewards_max", rewards_flat.max().item(), global_step)
                else:
                    # Episode mode: compute reward statistics from per_env_rewards
                    all_rewards = [r for env_rews in per_env_rewards_list for r in env_rews]
                    if len(all_rewards) > 0:
                        writer.add_scalar("stats/rewards_mean", np.mean(all_rewards), global_step)
                        writer.add_scalar("stats/rewards_std", np.std(all_rewards), global_step)
                        writer.add_scalar("stats/rewards_min", np.min(all_rewards), global_step)
                        writer.add_scalar("stats/rewards_max", np.max(all_rewards), global_step)
                
                # Advantage, return, and baseline statistics
                writer.add_scalar("stats/advantages_mean", b_advantages.mean().item(), global_step)
                writer.add_scalar("stats/advantages_std", b_advantages.std().item(), global_step)
                writer.add_scalar("stats/advantages_min", b_advantages.min().item(), global_step)
                writer.add_scalar("stats/advantages_max", b_advantages.max().item(), global_step)
                writer.add_scalar("stats/returns_mean", b_returns.mean().item(), global_step)
                writer.add_scalar("stats/returns_std", b_returns.std().item(), global_step)
                writer.add_scalar("stats/returns_min", b_returns.min().item(), global_step)
                writer.add_scalar("stats/returns_max", b_returns.max().item(), global_step)
                writer.add_scalar("stats/logprobs_mean", b_logprobs.mean().item(), global_step)
                writer.add_scalar("stats/logprobs_std", b_logprobs.std().item(), global_step)
                if args.use_value_fn:
                    writer.add_scalar("stats/values_mean", b_values.mean().item(), global_step)
                    writer.add_scalar("stats/values_std", b_values.std().item(), global_step)
                if args.return_type != "gae" and 'baseline_vals' in locals():
                    writer.add_scalar("stats/baseline_mean", baseline_vals.mean().item(), global_step)
                    writer.add_scalar("stats/baseline_std", baseline_vals.std().item(), global_step)
                
                # Gradient statistics
                writer.add_scalar("stats/grad_norm_mean", np.mean(grad_norms), global_step)
                writer.add_scalar("stats/grad_norm_std", np.std(grad_norms), global_step)
                writer.add_scalar("stats/grad_norm_max", np.max(grad_norms), global_step)
                writer.add_scalar("stats/grad_norm_min", np.min(grad_norms), global_step)
                
                # Policy ratio statistics (indicates how much policy is changing)
                writer.add_scalar("stats/policy_ratio_mean", np.mean(policy_ratios), global_step)
                writer.add_scalar("stats/policy_ratio_std", np.std(policy_ratios), global_step)

        mean_return = sum(return_deque) / len(return_deque) if len(return_deque) > 0 else 0
        pbar.set_postfix_str(f"updates={iteration}, mean_return={mean_return}")
        pbar.update(len(b_obs))

        # Early stop on total timesteps
        if global_step >= args.total_timesteps:
            break

    save_checkpoint(run_name, global_step, iteration, agent=agent, optimizer=optimizer)
    envs.close()
    writer.close()
