"""Physics-independent configuration and evaluation rules for PPO v5."""


REPORT_SEEDS = tuple(range(1701, 1737))
PPO_DEFAULTS = {
    "learning_rate": 1e-4,
    "final_learning_rate": 1e-5,
    "target_kl": .015,
    "n_steps": 1024,
    "batch_size": 1024,
    "n_epochs": 5,
    "clip_range": .10,
    "ent_coef": 5e-4,
    "max_grad_norm": .5,
}


def linear_lr(start, end):
    def schedule(progress_remaining):
        return end + (start - end) * min(1., max(0., progress_remaining))
    return schedule


class LiftV5Curriculum:
    def __init__(self):
        self.target = .15
        self.pass_streak = 0

    def update(self, full_successes, falls):
        self.pass_streak = self.pass_streak + 1 if full_successes >= 24 and falls == 0 else 0
        if self.pass_streak == 2:
            self.target = round(min(.30, self.target + .02), 2)
            self.pass_streak = 0
        return self.target


class BestLiftCheckpoint:
    def __init__(self):
        self.best = None
        self.best_step = None
        self.drop_streak = 0

    @staticmethod
    def rank(metrics):
        return metrics["successes"], -metrics["falls"], -metrics["mean_pull_slew_rms_N_s"]

    def record(self, metrics, step):
        improved = self.best is None or self.rank(metrics) > self.rank(self.best)
        if improved:
            self.best = dict(metrics)
            self.best_step = step
        drop = 5 * metrics["successes"] < 4 * self.best["successes"]
        self.drop_streak = self.drop_streak + 1 if drop else 0
        return improved, self.drop_streak == 2
