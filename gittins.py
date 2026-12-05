from abc import ABC, abstractmethod
import numpy as np
import matplotlib.pyplot as plt
from typing import List
from scipy import integrate, stats
from scipy.interpolate import interp1d

# Transform seconds to milliseconds
TIMESCALE = 10
# Max job len is 1000 seconds
MAX_JOB_LEN = TIMESCALE * 1000

class LogT:
    def __init__(self, a=0.0, b=np.inf):
        if a < 0 or b <= a:
            raise ValueError("Require 0 <= a < b")
        self.a = a
        self.b = b

    @property
    def __make_distribution_version__(self):
        return "1.16.0"

    @property
    def parameters(self):
        return {
            "df": (0, np.inf),
            "mu": (-np.inf, np.inf),
            "sigma": (0, np.inf),
        }

    @property
    def support(self):
        return (self.a, self.b)

    def _base_cdf(self, x, df, mu, sigma):
        x = np.asarray(x)
        with np.errstate(divide="ignore", invalid="ignore"):
            z = (np.log(x) - mu) / sigma
        return np.where(x <= 0, 0.0, stats.t.cdf(z, df))

    def _base_sf(self, x, df, mu, sigma):
        x = np.asarray(x)
        with np.errstate(divide="ignore", invalid="ignore"):
            z = (np.log(x) - mu) / sigma
        return np.where(x <= 0, 1.0, stats.t.sf(z, df))

    def _normalizer(self, df, mu, sigma):
        return (
            self._base_cdf(self.b, df, mu, sigma)
            - self._base_cdf(self.a, df, mu, sigma)
        )

    def pdf(self, x, df, mu, sigma):
        x = np.asarray(x)
        safe_x = np.maximum(x, np.finfo(float).tiny)
        z = (np.log(safe_x) - mu) / sigma

        density = stats.t.pdf(z, df) / (safe_x * sigma)
        density /= self._normalizer(df, mu, sigma)

        return np.where(
            (x >= self.a) & (x <= self.b), density, 0.0
        )

    def cdf(self, x, df, mu, sigma):
        x = np.asarray(x)
        result = (
            self._base_cdf(x, df, mu, sigma)
            - self._base_cdf(self.a, df, mu, sigma)
        ) / self._normalizer(df, mu, sigma)

        return np.clip(result, 0.0, 1.0)

    def ccdf(self, x, df, mu, sigma):
        x = np.asarray(x)
        result = (
            self._base_sf(x, df, mu, sigma)
            - self._base_sf(self.b, df, mu, sigma)
        ) / self._normalizer(df, mu, sigma)

        return np.clip(result, 0.0, 1.0)

    def icdf(self, q, df, mu, sigma):
        q = np.asarray(q)
        fa = self._base_cdf(self.a, df, mu, sigma)
        fb = self._base_cdf(self.b, df, mu, sigma)

        result = np.exp(
            mu + sigma * stats.t.ppf(
                fa + q * (fb - fa), df
            )
        )
        return np.where(q <= 0, self.a,
                        np.where(q >= 1, self.b, result))

    def sample(self, shape, *, df, mu, sigma, rng=None):
        if rng is None:
            rng = np.random.default_rng()

        q = rng.random(shape)
        return self.icdf(q, df, mu, sigma)

logt = stats.make_distribution(
    LogT(a=0.0, b=MAX_JOB_LEN)
)

class Job():
    def __init__(self, arrival_time):
        self.arrival_time = arrival_time

    def init(self, service_time):
        self.service_time = service_time
        self.completed = False
        self.ran_for = 0
        self.waiting_time = 0
        self.response_time = 0

    def run(self, t, dt):
        assert t >= self.arrival_time
        assert not self.completed
        
        self.ran_for += dt
        if self.ran_for >= self.service_time:
            self.completed = True
            self.waiting_time = t - self.arrival_time - self.service_time
            self.response_time = t - self.arrival_time

class SchedulingPolicy():
    @abstractmethod
    def schedule():
        pass

class Gittins(SchedulingPolicy):
    @staticmethod
    def _gittins_index(dist, attained_service: float, grid_tail: np.ndarray, cum_surv_tail: np.ndarray) -> float:
        surv_a = dist.ccdf(attained_service)
        if surv_a <= 1e-12:
            return np.inf

        mask = grid_tail > attained_service
        if not np.any(mask):
            return np.inf

        b_vals = grid_tail[mask]
        cum_b = cum_surv_tail[mask]
        cum_a = np.interp(attained_service, grid_tail, cum_surv_tail)

        prob_complete = surv_a - dist.ccdf(b_vals)
        expected_work = cum_b - cum_a

        ratios = np.divide(
            prob_complete,
            expected_work,
            out=np.zeros_like(prob_complete),
            where=expected_work > 1e-15,
        )
        return float(np.max(ratios))

    def __init__(self, service_dist, num_points: int = 500):
        self.service_dist = service_dist

        dist_upper = service_dist.icdf(0.9999)

        fine_grid = np.linspace(0.0, dist_upper, num_points * 10)
        fine_sf = service_dist.ccdf(fine_grid)
        cum_surv = integrate.cumulative_trapezoid(fine_sf, fine_grid, initial=0.0)

        grid = np.linspace(0.0, dist_upper, num_points)
        indices = [
            self._gittins_index(service_dist, a, fine_grid, cum_surv)
            for a in grid
        ]

        self.tick_grid = grid * TIMESCALE
        self.tick_indices = np.array(indices) / TIMESCALE

    def schedule(self, active_jobs: List[Job]) -> int:
        if len(active_jobs) == 1:
            return 0
        ran = [job.ran_for for job in active_jobs]
        scores = np.interp(ran, self.tick_grid, self.tick_indices)
        return int(np.argmax(scores))

class Serpt(SchedulingPolicy):
    @staticmethod
    def _serpt_rank(dist, attained_service: float) -> float:
        surv_a = dist.ccdf(attained_service)
        if surv_a <= 1e-12:
            return 0.0

        integral, _ = integrate.quad(dist.ccdf, attained_service, dist.support()[1])
        return integral / surv_a

    def __init__(self, service_dist):
        self.service_dist = service_dist
        upper = service_dist.icdf(0.9999)

        grid = np.linspace(0, upper, 500)
        ranks = [Serpt._serpt_rank(service_dist, a) for a in grid]

        self.tick_grid = grid * TIMESCALE
        self.tick_ranks = np.array(ranks) * TIMESCALE

    def schedule(self, active_jobs: List[Job]) -> int:
        if len(active_jobs) == 1:
            return 0
        ran = [job.ran_for for job in active_jobs]
        scores = np.interp(ran, self.tick_grid, self.tick_ranks)
        return int(np.argmin(scores))

# Models M/G/1 queue
class Queue():
    def __init__(self, njobs, arrival_rate):
        self.njobs = njobs
        self.t = 0
        self.active_service_index = None

        # Keep the order of this list stable
        self.waiting_jobs = []
        arrival_times = stats.expon(scale=1 / arrival_rate).rvs(size=self.njobs) * TIMESCALE
        arrival_times = np.cumsum(np.rint(arrival_times).astype(int))
        for arrival_time in arrival_times:
            self.waiting_jobs.append(Job(arrival_time))

        self.active_jobs = []
        self.completed_jobs = []

    def simulate(self, service_dist, policy: SchedulingPolicy):
        service_times = np.rint(service_dist.sample((self.njobs,)) * TIMESCALE).astype(int)
        for (job, service_time) in zip(self.waiting_jobs, service_times):
            job.init(service_time)

        while len(self.completed_jobs) != self.njobs:
            self.tick(policy)
        print("Arrival: ", list(x.arrival_time for x in self.completed_jobs))
        print("Service time: ", np.mean([x.service_time for x in self.completed_jobs]) / TIMESCALE)
        print("Response time: ", np.mean([x.response_time for x in self.completed_jobs]) / TIMESCALE)
        print("Waiting time: ", np.mean([x.waiting_time for x in self.completed_jobs]) / TIMESCALE)
        print(f"Finished")

    def tick(self, policy: SchedulingPolicy):
        if not self.active_jobs and self.waiting_jobs:
            self.t = max(self.t, self.waiting_jobs[0].arrival_time)
        if self.t % 10000 == 0:
            print(f"t: {self.t}, {len(self.active_jobs)}")

        while self.waiting_jobs and self.waiting_jobs[0].arrival_time <= self.t:
            self.active_jobs.append(self.waiting_jobs.pop(0))

        if len(self.active_jobs) > 0:
            index = policy.schedule(self.active_jobs)
            self.active_jobs[index].run(self.t, 1)
            if self.active_jobs[index].completed:
                self.completed_jobs.append(self.active_jobs.pop(index))
        self.t += 1

if __name__ == '__main__':
    arrival_rate = 0.5
    # service_dist = stats.expon(scale=1 / (2 * arrival_rate))
    small_dist = logt(df=3.5, mu=5.7, sigma=0.2)
    medium_dist = logt(df=3.5, mu=7, sigma=0.2)
    large_dist = logt(df=3.5, mu=8.3, sigma=0.2)
    service_dist = stats.Mixture([small_dist, medium_dist, large_dist], weights=[0.3, 0.4, 0.3])

    gittins = Gittins(service_dist)
    serpt = Serpt(service_dist)

    q = Queue(njobs=100, arrival_rate=0.5)
    print("-> Gittins")
    q.simulate(service_dist, gittins)
    print("-> Serpt")
    q.simulate(service_dist, serpt)
