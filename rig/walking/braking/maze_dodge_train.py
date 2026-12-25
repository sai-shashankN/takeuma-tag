"""Train the maze runner by imitation and PPO against frozen chasers."""
import argparse
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from brake_nav import DEFAULT_CHECKPOINT, RUNS, run_path
from maze_chase import CHASER, OUTCOMES, RUNNER, RUNNER_DIM, GameStats, MazeChase, load_policy, save_policy
from maze_chase_train import (BETAS, SNAPSHOT_INTERVAL, DaggerLabels, Matchups, Pool, fit_dagger, freeze,
                              keep_log_until, optimizer, update)
from maze_dodge import (DUO_POLICY, DodgeBand, Dodger, DuoRunner, ModeStats, load_runner, threat,
                        widen_dodger, with_mode)
from walker_bank import set_game_pushes

IMITATION_ROUNDS = (15, 30, 55, 75)
IMITATION_WEIGHTS = (1., .7, .2, 0.)


def schedules(round_number, *, imitation_rounds=IMITATION_ROUNDS, imitation_weights=IMITATION_WEIGHTS,
              floor_std=.2, floor_until=200, floor_end=400, final_floor=-2.):
    weight = float(np.interp(round_number, imitation_rounds, imitation_weights))
    floor = float(np.interp(round_number, (floor_until, floor_end), (math.log(floor_std), final_floor)))
    return weight, floor


@torch.no_grad()
def runner_labels(game, obs, initial, dodger, threatened):
    labels = initial.actor(obs)
    labels[threatened] = dodger(game, threatened)
    return labels.clamp_(-2.5, 2.5)


def snapshots(folder, side):
    return sorted((int(path.stem.split("-")[-1]), path) for path in folder.glob(f"{side}-*.pt")
                  if path.stem.removeprefix(f"{side}-").isdigit())


def chaser_pool(args):
    files = snapshots(args.chasers, "chaser")
    if not files:
        raise SystemExit(f"{args.chasers} has no numbered chaser snapshots")
    history = [path for number, path in files if number % args.history_interval == 0]
    pool = Pool(load_policy(files[-1][1], CHASER, args.device), ("guide", "pursuit"),
                newest_share=args.newest_share, permanent_share=args.permanent_share, capacity=len(history))
    for path in history:
        pool.add(load_policy(path, CHASER, args.device))
    return pool


class RunnerTraining:
    def __init__(self, game, net, initial, dodger, matchups, threat_distance, *, duo=None):
        self.game, self.net, self.initial = game, net, initial
        self.dodger, self.matchups, self.threat_distance = dodger, matchups, threat_distance
        self.band = DodgeBand(duo.on, duo.off) if duo else None
        self.duo = duo
        self.stats = GameStats(game)
        self.start_outcomes = torch.zeros((2, len(OUTCOMES)), dtype=torch.long, device=game.device)
        self.threatened = torch.zeros((), dtype=torch.long, device=game.device)

    @torch.no_grad()
    def collect(self, cycles, *, mix=None, imitation=True):
        game, net = self.game, self.net
        self.stats.clear_round()
        self.start_outcomes.zero_()
        self.threatened.zero_()
        trajectories, dataset, scrapes, falls, steps = [], [], [], [], []
        obs, chaser_obs = game.obs()
        eligible = torch.ones_like(game.t, dtype=torch.bool)
        if self.band:
            if mix is not None:
                raise ValueError("Two-part runner training does not use imitation")
            imitation = False
            self.modes = ModeStats(game)
            if self.band.mode is None:
                self.band.advance(game)
            obs = with_mode(obs, self.band.mode)
        for _ in range(cycles):
            nearby = (self.band.distance <= self.threat_distance if self.band
                      else threat(game, self.threat_distance))
            self.threatened += nearby.sum()
            dist = net.dist(obs)
            labels = (runner_labels(game, obs, self.initial, self.dodger, nearby) if imitation
                      else torch.zeros_like(dist.mean))
            if self.band:
                eligible = self.band.mode
                raw = self.duo.collector(obs[:, :-1].contiguous())
                raw[eligible] = torch.normal(dist.mean[eligible], dist.stddev[eligible])
            elif mix is None:
                raw = dist.sample()
            else:
                use_label = torch.rand(game.n, device=game.device) < mix
                raw = torch.where(use_label[:, None], labels, dist.mean)
                dataset.append(torch.cat((obs, labels), -1))
                steps.append(game.t.clone())
            chaser_raw = torch.full_like(raw, torch.nan)  # Every chaser must be steered by its opponent.
            self.matchups.actions(CHASER, chaser_obs, chaser_raw)
            if not chaser_raw.isfinite().all():
                raise RuntimeError("a chaser got no command")
            rewards, done, info = game.step((raw, chaser_raw))
            if self.band:
                self.modes.add(self.band, info)
            self.stats.add(info, done)
            self.stats.finish(done)
            outcome = info["outcome"]
            slots = game.started_close.long() * len(OUTCOMES) + outcome
            self.start_outcomes.view(-1).scatter_add_(0, slots, done.long())
            if mix is not None:
                scrapes.append(info["scrape"][RUNNER])
                falls.append(info["causes"][RUNNER] != 0)
            if done.any():
                ids = done.nonzero(as_tuple=True)[0]
                self.matchups.finish(ids.cpu().numpy(), outcome[ids].tolist())
                game.reset(done)
            successor, chaser_obs = game.obs()
            if self.band:
                # Carry the successor's mode into the next decision, including across rounds.
                successor = with_mode(successor, self.band.advance(game, reset=done))
            if mix is None:
                trajectories.append((obs, raw, dist.log_prob(raw).sum(-1), net.critic(obs).squeeze(-1),
                                     net.critic(successor).squeeze(-1), done, rewards[RUNNER], eligible, labels))
            obs = successor
        if mix is None:
            return trajectories
        return tuple(map(torch.stack, (dataset, scrapes, falls, steps)))

    def start_stats(self):
        result = {}
        for start, counts in zip(("normal", "close"), self.start_outcomes[:, 1:].tolist()):
            ended = sum(counts)
            result[f"{start}_start_games_ended"] = ended
            result[f"{start}_start_outcome_shares"] = {
                key: count / ended if ended else None for key, count in zip(OUTCOMES[1:], counts)
            }
        return result


def train(args):
    out = run_path(args.name)
    saved = snapshots(out, "runner") if args.resume else []
    phase_a_path = out / "runner-phase-a.pt"
    last, source = saved[-1] if saved else (0, phase_a_path)
    if args.resume and not source.is_file():
        raise SystemExit(f"{out} has no runner snapshots to resume")
    checkpoint = torch.load(source, map_location=args.device, weights_only=True) if args.resume else None
    duo_resume = checkpoint is not None and checkpoint.get("policy") == DUO_POLICY
    init_checkpoint = None if args.resume else torch.load(args.init, map_location=args.device, weights_only=True)
    duo_init = init_checkpoint is not None and init_checkpoint.get("policy") == DUO_POLICY
    if duo_init and not args.collector:
        raise SystemExit("A two-part --init checkpoint requires --collector")
    if args.collector or duo_resume:
        if args.phase_a_rounds or any(args.imitation_weights):
            raise SystemExit("Two-part runner training requires --phase-a-rounds 0 and zero --imitation-weights")
        if args.resume and not duo_resume:
            raise SystemExit("--collector cannot resume a plain runner checkpoint; use --init to start a new run")
    seed = args.seed + last
    torch.manual_seed(seed)
    if torch.device(args.device).type == "cpu":
        torch.set_num_threads(1)
    duo = initial = None
    if duo_resume:
        duo = load_runner(source, args.device, saved=checkpoint)
        net = duo.dodger
    elif duo_init:
        duo = load_runner(args.init, args.device, saved=init_checkpoint)
        collector = load_policy(args.collector, RUNNER, args.device).actor.state_dict()
        saved_collector = duo.collector.state_dict()
        if collector.keys() != saved_collector.keys() or any(
            not torch.equal(collector[key], value) for key, value in saved_collector.items()
        ):
            raise SystemExit("--collector weights differ from the collector in the two-part --init checkpoint")
        net = duo.dodger
    else:
        initial = freeze(load_policy(args.init, RUNNER, args.device, saved=init_checkpoint))
        if initial.actor[0].in_features != RUNNER_DIM:
            raise SystemExit("--init must be a maze chase runner checkpoint")
        net = load_policy(source if args.resume else args.init, RUNNER, args.device,
                          saved=checkpoint if args.resume else init_checkpoint)
        if args.collector:
            collector = load_policy(args.collector, RUNNER, args.device).actor
            if collector[0].in_features != RUNNER_DIM:
                raise SystemExit("--collector must be a maze chase runner checkpoint")
            duo = DuoRunner(collector, widen_dodger(net))
    opt = optimizer(net)
    pool = chaser_pool(args)
    game = MazeChase(args.envs, args.device, args.checkpoint, seed, args.points,
                     close_starts=args.close_starts, runner_fall_extra=args.runner_fall_extra,
                     runner_wall_cost=args.runner_wall_cost, runner_time_cost=args.runner_time_cost,
                     chaser_time_cost=args.chaser_time_cost, chaser_timeout=args.chaser_timeout)
    set_game_pushes(game, args.pushes == "on")
    dodger = None if duo else Dodger(game, runner_speed=args.runner_speed, chaser_speed=args.chaser_speed,
                                     lead=args.lead, spare=args.spare, turn_rate=args.turn_rate,
                                     turn_threshold=args.turn_threshold)
    matchups = Matchups(game, (None, pool), np.random.default_rng(seed + 200), seat=CHASER,
                        sampled_share=args.sampled_share)
    matchups.reset(np.arange(game.n))
    runner = RunnerTraining(game, net, initial, dodger, matchups, args.threat_distance, duo=duo)

    def save(path, iteration):
        if duo:
            duo.save(path, game.k, iteration)
        else:
            save_policy(net, RUNNER, path, game.k, iteration)

    out.mkdir(parents=True, exist_ok=True)
    iteration = keep_log_until(out, last, phase="B") if args.resume else 0
    with (out / "log.jsonl").open("a" if args.resume else "w") as log:
        def write(phase, phase_round, began, imitation_weight, updates, **extra):
            nonlocal iteration
            iteration += 1
            row = dict(phase=phase, round=iteration, phase_round=phase_round, block_side="runner", K=game.k,
                       runner_init=str(args.init), pushes=args.pushes, walker=str(args.checkpoint),
                       runner_wall_cost=args.runner_wall_cost, runner_time_cost=args.runner_time_cost,
                       chaser_time_cost=args.chaser_time_cost, chaser_timeout=args.chaser_timeout,
                       max_episode_cycles=int(game.t.max()),
                       seconds=time.perf_counter() - began, imitation_weight=imitation_weight,
                       log_std=net.log_std.tolist(), pfsp={"chaser": pool.metrics()},
                       threat_share=int(runner.threatened) / runner.stats.decisions,
                       updates={"runner": updates, "chaser": None}, **runner.stats.row(), **runner.start_stats(), **extra)
            log.write(json.dumps(row, allow_nan=False) + "\n")
            log.flush()
            print(f"{phase} {phase_round:4d} runner games={row['games_ended']} seconds={row['seconds']:.3f}", flush=True)

        if not args.resume and not duo:
            bc_opt = torch.optim.Adam(net.actor.parameters(), lr=1e-3)
            dataset = game.runner.history.new_empty((0, RUNNER_DIM + 2))
            buffer = DaggerLabels()
            for i in range(args.phase_a_rounds):
                began = time.perf_counter()
                beta = args.dagger_betas[min(i, len(args.dagger_betas) - 1)]
                batch = runner.collect(args.dagger_cycles, mix=beta)
                rows, dropped = buffer.add(*batch, final_steps=game.t if i + 1 == args.phase_a_rounds else None)
                dataset, loss = fit_dagger(net.actor, bc_opt, dataset, rows)
                write("A", i + 1, began, 1., dict(bc_mse=loss), beta=beta, rows_kept=len(rows),
                      rows_dropped=dropped, rows_pending=buffer.pending_rows, dataset_rows=len(dataset))
        if not args.resume:
            with torch.no_grad():
                net.log_std.fill_(math.log(args.initial_std))
            save(phase_a_path, 0)

        for i in range(last + 1, args.iters + 1):
            began = time.perf_counter()
            weight, floor = schedules(i, imitation_rounds=args.imitation_rounds,
                                      imitation_weights=args.imitation_weights, floor_std=args.floor_std,
                                      floor_until=args.floor_until, floor_end=args.floor_end,
                                      final_floor=args.final_floor)
            train_actor = i > args.critic_warmup
            trajectories = runner.collect(args.cycles, imitation=train_actor and weight > 0)
            updates = update(net, opt, trajectories, train_actor=train_actor, beta=weight,
                             reward_scale=args.reward_scale, log_std_floor=floor)
            mode_stats = {"modes": runner.modes.row()} if duo else {}
            write("B", i, began, weight, updates, log_std_floor=floor, **mode_stats)
            if i % args.snapshot_interval == 0:
                path = out / f"runner-{i:06d}.pt"
                temp = path.with_suffix(".tmp")
                save(temp, i)
                temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--init", type=Path, default=RUNS / "maze-chase1" / "runner-001025.pt")
    parser.add_argument("--collector", type=Path, help="frozen maze chase runner for decisions outside dodge mode")
    parser.add_argument("--chasers", type=Path, default=RUNS / "maze-chase1")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--name", default="maze-dodge")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--envs", type=int, default=1024)
    parser.add_argument("--cycles", type=int, default=16)
    parser.add_argument("--points", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--iters", type=int, default=400, help="target number of phase B rounds")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--pushes", choices=("on", "off"), default="off", help="random shoves on both riders")
    parser.add_argument("--close-starts", type=float, default=.5)
    parser.add_argument("--runner-fall-extra", type=float, default=0.)
    parser.add_argument("--runner-wall-cost", type=float, default=.2, help="runner cost per decision near a wall")
    parser.add_argument("--runner-speed", type=float, default=1.)
    parser.add_argument("--chaser-speed", type=float, default=1.)
    parser.add_argument("--lead", type=float, default=1.5)
    parser.add_argument("--spare", type=float, default=3.)
    parser.add_argument("--turn-rate", type=float, default=.5)
    parser.add_argument("--turn-threshold", type=float, default=.6)
    parser.add_argument("--threat-distance", type=float, default=20.)
    parser.add_argument("--newest-share", type=float, default=.35)
    parser.add_argument("--permanent-share", type=float, default=.15)
    parser.add_argument("--sampled-share", type=float, default=.3)
    parser.add_argument("--history-interval", type=int, default=100)
    parser.add_argument("--phase-a-rounds", type=int, default=len(BETAS))
    parser.add_argument("--dagger-cycles", type=int, default=128)
    parser.add_argument("--dagger-betas", type=float, nargs="+", default=BETAS)
    parser.add_argument("--initial-std", type=float, default=.3)
    parser.add_argument("--critic-warmup", type=int, default=15)
    parser.add_argument("--imitation-rounds", type=int, nargs="+", default=IMITATION_ROUNDS)
    parser.add_argument("--imitation-weights", type=float, nargs="+", default=IMITATION_WEIGHTS)
    parser.add_argument("--floor-std", type=float, default=.2)
    parser.add_argument("--floor-until", type=int, default=200)
    parser.add_argument("--floor-end", type=int, default=400)
    parser.add_argument("--final-floor", type=float, default=-2.)
    parser.add_argument("--reward-scale", type=float, default=1.)
    parser.add_argument("--runner-time-cost", type=float, default=.03)
    parser.add_argument("--chaser-time-cost", type=float, default=0.)
    parser.add_argument("--chaser-timeout", type=float, default=.5, help="chaser timeout payoff as a fraction of the loss")
    parser.add_argument("--snapshot-interval", type=int, default=SNAPSHOT_INTERVAL)
    args = parser.parse_args()
    if min(args.envs, args.cycles, args.dagger_cycles, args.history_interval, args.snapshot_interval) < 1:
        parser.error("envs, cycles and sampling intervals must be positive")
    if min(args.iters, args.phase_a_rounds, args.critic_warmup) < 0:
        parser.error("round counts must be nonnegative")
    shares = (args.close_starts, args.newest_share, args.permanent_share, args.sampled_share, *args.dagger_betas)
    if not all(0. <= p <= 1. for p in shares) or args.newest_share + args.permanent_share > 1.:
        parser.error("shares must be in [0, 1] and newest and permanent shares must sum to at most 1")
    if not all(math.isfinite(x) and x > 0 for x in (args.runner_speed, args.chaser_speed, args.turn_rate)):
        parser.error("speeds and turn rate must be finite and positive")
    if not math.isfinite(args.runner_wall_cost) or args.runner_wall_cost < 0.:
        parser.error("--runner-wall-cost must be finite and nonnegative")
    for option, cost in (("--runner-time-cost", args.runner_time_cost), ("--chaser-time-cost", args.chaser_time_cost)):
        if not math.isfinite(cost) or cost < 0.:
            parser.error(f"{option} must be finite and nonnegative")
    if not math.isfinite(args.chaser_timeout):
        parser.error("--chaser-timeout must be finite")
    if args.floor_until >= args.floor_end or not (
        0. < args.initial_std <= math.exp(-.5) and 0. < args.floor_std <= math.exp(-.5)
        and math.isfinite(args.final_floor) and args.final_floor <= -.5
    ):
        parser.error("invalid log_std settings")
    if (len(args.imitation_rounds) != len(args.imitation_weights)
            or any(a >= b for a, b in zip(args.imitation_rounds, args.imitation_rounds[1:]))
            or not all(math.isfinite(w) and w >= 0 for w in args.imitation_weights)):
        parser.error("imitation rounds must increase and match finite, nonnegative weights")
    train(args)


if __name__ == "__main__":
    main()
