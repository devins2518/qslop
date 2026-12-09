from abc import ABC, abstractmethod
import numpy as np
import matplotlib.pyplot as plt
from typing import List
from scipy import integrate, stats
from scipy.interpolate import interp1d

# Transform seconds to deciseconds
TIMESCALE = 10
# Max job len is 10000 seconds
MAX_JOB_LEN = 10000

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

logt = stats.make_distribution(LogT(a=0.0, b=MAX_JOB_LEN))

class JobList():
    def __init__(self, njobs, arrival_times, service_times):
        self.arrival_times = np.asarray(arrival_times, dtype=np.int64)
        self.service_times = np.asarray(service_times, dtype=np.int64)
        self.completed = np.full(njobs, False, dtype=bool)
        self.ran_for = np.full(njobs, 0, dtype=np.int64)
        self.waiting_times = np.full(njobs, 0, dtype=np.int64)
        self.response_times = np.full(njobs, 0, dtype=np.int64)

    def reset(self):
        self.completed.fill(False)
        self.ran_for.fill(0)
        self.waiting_times.fill(0)
        self.response_times.fill(0)

class Job():
    def __init__(self, job_list, id):
        self.job_list = job_list
        self.id = id

    @property
    def arrival_time(self):
        return self.job_list.arrival_times[self.id]

    @property
    def service_time(self):
        return self.job_list.service_times[self.id]

    @property
    def ran_for(self):
        return self.job_list.ran_for[self.id]

    @ran_for.setter
    def ran_for(self, value):
        self.job_list.ran_for[self.id] = value

    @property
    def completed(self):
        return self.job_list.completed[self.id]

    @completed.setter
    def completed(self, value):
        self.job_list.completed[self.id] = value

    @property
    def waiting_time(self):
        return self.job_list.waiting_times[self.id]

    @waiting_time.setter
    def waiting_time(self, value):
        self.job_list.waiting_times[self.id] = value

    @property
    def response_time(self):
        return self.job_list.response_times[self.id]

    @response_time.setter
    def response_time(self, value):
        self.job_list.response_times[self.id] = value

    def reset(self):
        self.completed = False
        self.ran_for = 0
        self.waiting_time = 0
        self.response_time = 0

    def run(self, t, dt):
        # assert t >= self.arrival_time
        # assert not self.completed
        
        self.ran_for += dt
        if self.ran_for >= self.service_time:
            self.completed = True
            self.waiting_time = t + dt - self.arrival_time - self.service_time
            self.response_time = t + dt - self.arrival_time

class SchedulingPolicy(ABC):
    @abstractmethod
    def rank(self, active_jobs: List[Job]) -> List[float]:
        pass

    def schedule(self, active_jobs: List[Job]):
        if len(active_jobs) == 1:
            return 0
        return int(np.argmin(self.rank(active_jobs)))

class Gittins(SchedulingPolicy):
    @staticmethod
    def _gittins_index(dist, attained_service: float, grid_tail: np.ndarray, cum_surv_tail: np.ndarray) -> float:
        surv_a = dist.ccdf(attained_service)
        if surv_a <= np.finfo(float).tiny:
            return -np.inf

        mask = grid_tail > attained_service
        if not np.any(mask):
            return -np.inf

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
        return -float(np.max(ratios))

    def __init__(self, service_dist, num_points: int = 2000):
        self.service_dist = service_dist

        support_upper = service_dist.support()[1]

        # For unbounded distributions, use a numerical cutoff.
        if np.isinf(support_upper):
            support_upper = service_dist.icdf(0.9999)

        fine_grid = np.linspace(0.0, support_upper, num_points * 10)
        fine_sf = service_dist.ccdf(fine_grid)
        cum_surv = integrate.cumulative_trapezoid(
            fine_sf, fine_grid, initial=0.0
        )

        # Exclude the endpoint: Gittins index there is undefined
        # as there are no larger candidate service thresholds.
        grid = np.linspace(
            0.0, support_upper, num_points, endpoint=False
        )

        indices = [
            self._gittins_index(service_dist, a, fine_grid, cum_surv)
            for a in grid
        ]

        self.tick_grid = grid * TIMESCALE
        self.tick_indices = np.array(indices) / TIMESCALE

    def rank(self, active_jobs: List[Job]) -> List[float]:
        ran_for = np.fromiter(
            (job.ran_for for job in active_jobs),
            dtype=np.intp,
            count=len(active_jobs)
        )
        return np.interp(ran_for, self.tick_grid, self.tick_indices)

class Serpt(SchedulingPolicy):
    @staticmethod
    def _serpt_rank(dist, attained_service: float) -> float:
        surv_a = dist.ccdf(attained_service)
        if surv_a <= 0:
            return np.inf

        integral, _ = integrate.quad(dist.ccdf, attained_service, dist.support()[1])
        return integral / surv_a

    def __init__(self, service_dist, num_points=2000):
        self.service_dist = service_dist
        upper = service_dist.support()[1]
        if np.isinf(upper):
            upper = service_dist.icdf(0.9999)
        fine_grid = np.linspace(
            0.0, upper, num_points * 10
        )
        fine_sf = service_dist.ccdf(fine_grid)
        cum_surv = integrate.cumulative_trapezoid(
            fine_sf,
            fine_grid,
            initial=0.0
        )
        grid = np.linspace(
            0.0, upper, num_points, endpoint=False
        )
        surv = service_dist.ccdf(grid)
        integral_remaining = (
            cum_surv[-1] - np.interp(
                grid, fine_grid, cum_surv
            )
        )
        ranks = np.divide(
            integral_remaining,
            surv,
            out=np.full_like(integral_remaining, np.inf),
            where=surv > 0
        )
        self.tick_grid = grid * TIMESCALE
        self.tick_ranks = ranks * TIMESCALE

    def rank(self, active_jobs):
        ran_for = np.fromiter(
            (job.ran_for for job in active_jobs),
            dtype=np.intp,
            count=len(active_jobs)
        )

        return np.interp(ran_for, self.tick_grid, self.tick_ranks)

# Models M/G/1 queue
class Queue():
    def __init__(self, njobs, arrival_rate, service_dist):
        self.njobs = njobs
        self.t = 0
        self.next_job = 0

        # Keep the order of this list stable
        arrival_times = stats.expon(scale=1 / arrival_rate).rvs(size=self.njobs) * TIMESCALE
        arrival_times = np.cumsum(np.rint(arrival_times).astype(int))
        service_times = np.rint(service_dist.sample((self.njobs,)) * TIMESCALE).astype(int)
        self.job_list = JobList(self.njobs, arrival_times, service_times)
        self.jobs = [Job(self.job_list, i) for i in range(self.njobs)]

        self.active_jobs = []
        self.completed_jobs = []

    def simulate(self, policy: SchedulingPolicy):
        self.t = 0
        self.next_job = 0

        self.active_jobs = []
        self.completed_jobs = []
        self.job_list.reset()

        while len(self.completed_jobs) != self.njobs:
            self.tick(policy)

        print("Service time:", np.mean([x.service_time for x in self.jobs]) / TIMESCALE)
        print("Response time:", np.mean([x.response_time for x in self.jobs]) / TIMESCALE)
        print("Waiting time:", np.mean([x.waiting_time for x in self.jobs]) / TIMESCALE)
        print("Finished")

    def tick(self, policy: SchedulingPolicy):
        if not self.active_jobs and self.next_job < self.njobs:
            self.t = max(self.t, self.jobs[self.next_job].arrival_time)
        # if self.t % 10000 == 0:
        #     print(f"t: {self.t}, {len(self.active_jobs)}")

        while self.next_job < self.njobs and self.jobs[self.next_job].arrival_time <= self.t:
            self.active_jobs.append(self.jobs[self.next_job])
            self.next_job += 1

        if len(self.active_jobs) > 0:
            index = policy.schedule(self.active_jobs)
            self.active_jobs[index].run(self.t, 1)
            if self.active_jobs[index].completed:
                self.completed_jobs.append(self.active_jobs[index])
                # Swap index to end and pop
                self.active_jobs[index] = self.active_jobs[-1]
                self.active_jobs.pop()
        self.t += 1

def main():
    small_dist = logt(df=3.5, mu=5.7, sigma=0.2)
    medium_dist = logt(df=3.5, mu=7, sigma=0.2)
    large_dist = logt(df=3.5, mu=8.3, sigma=0.2)
    service_dist = stats.Mixture([small_dist, medium_dist, large_dist], weights=[0.4, 0.3, 0.3])
    predicted_service_dist = stats.Mixture([small_dist, medium_dist, large_dist], weights=[0.41, 0.29, 0.3])
    print(f"true distribution: u={service_dist.mean()}, sigma={np.sqrt(service_dist.variance())}")
    print(f"predicted distribution: u={predicted_service_dist.mean()}, sigma={np.sqrt(predicted_service_dist.variance())}")


    arrival_rate = .75 / service_dist.mean()
    q = Queue(njobs=100, arrival_rate=0.5, service_dist=service_dist)
    print("-> Gittins w/ true distribution:")
    gittins = Gittins(service_dist)
    # start = time.perf_counter()
    q.simulate(gittins)
    # print(f"gittins runtime: {time.perf_counter() - start}")
    print("-> Serpt w/ true distribution")
    serpt = Serpt(service_dist)
    # start = time.perf_counter()
    q.simulate(serpt)
    # print(f"serpt runtime: {time.perf_counter() - start}")
    # print("-> Gittins w/ predicted distribution:")
    # gittins = Gittins(predicted_service_dist)
    # q.simulate(gittins)
    # print("-> Serpt w/ predicted distribution")
    # serpt = Serpt(predicted_service_dist)
    # q.simulate(serpt)

if __name__ == '__main__':
    main()
