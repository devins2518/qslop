from abc import ABC, abstractmethod
import numpy as np
import matplotlib.pyplot as plt
from typing import List
from scipy import integrate, stats
from scipy.interpolate import interp1d
from numba import njit
import time

# Simulate at a higher fidelity
TIMESCALE = 1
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

@njit
def compute_gittins(surv, cum_surv):
    n = len(surv) - 1
    indices = np.full(n, -np.inf)

    # Future points, ordered by decreasing x coordinate.
    hull = np.empty(n + 1, dtype=np.int64)
    hull[0] = n
    hull_size = 1

    for i in range(n - 1, -1, -1):
        x0 = cum_surv[i]
        y0 = surv[i]

        # Query only when this starting point is valid.
        if y0 > 1e-300:
            # Binary search in increasing-x order.
            # The hull itself is stored in decreasing-x order.
            lo = 0
            hi = hull_size - 1

            while lo < hi:
                mid = (lo + hi) // 2

                j1 = hull[hull_size - 1 - mid]
                j2 = hull[hull_size - 2 - mid]

                d1 = cum_surv[j1] - x0
                d2 = cum_surv[j2] - x0

                r1 = -np.inf
                r2 = -np.inf

                if d1 > 1e-15:
                    r1 = (y0 - surv[j1]) / d1

                if d2 > 1e-15:
                    r2 = (y0 - surv[j2]) / d2

                if r2 > r1:
                    lo = mid + 1
                else:
                    hi = mid

            j = hull[hull_size - 1 - lo]
            denominator = cum_surv[j] - x0

            if denominator > 1e-15:
                indices[i] = -max(
                    0.0,
                    (y0 - surv[j]) / denominator
                )
            else:
                indices[i] = 0.0

        # Insert the current point into the lower convex hull.
        # Skip duplicate x coordinates: the existing future point
        # dominates the current point.
        if x0 < cum_surv[hull[hull_size - 1]]:
            while hull_size >= 2:
                a = hull[hull_size - 2]
                b = hull[hull_size - 1]

                cross = (
                    (cum_surv[b] - cum_surv[a]) *
                    (surv[i] - surv[a])
                    -
                    (surv[b] - surv[a]) *
                    (cum_surv[i] - cum_surv[a])
                )

                # Descending-x lower hull:
                # retain clockwise turns.
                if cross < 0.0:
                    break

                hull_size -= 1

            hull[hull_size] = i
            hull_size += 1

    return indices

class Gittins(SchedulingPolicy):
    def __init__(self, service_dist):
        self.service_dist = service_dist
        n = TIMESCALE * MAX_JOB_LEN

        grid = np.arange(n + 1) / TIMESCALE
        surv = service_dist.ccdf(grid)

        cum_surv = integrate.cumulative_trapezoid(surv, grid, initial=0.0)

        self.tick_indices = compute_gittins(surv, cum_surv)

    def rank(self, active_jobs: List[Job]) -> List[float]:
        ran_for = np.fromiter(
            (job.ran_for for job in active_jobs),
            dtype=np.intp,
            count=len(active_jobs)
        )
        return self.tick_indices[ran_for]

class Serpt(SchedulingPolicy):
    def __init__(self, service_dist):
        self.service_dist = service_dist
        n = TIMESCALE * MAX_JOB_LEN

        grid = np.arange(n + 1, dtype=np.float64) / TIMESCALE
        surv = np.asarray(service_dist.ccdf(grid), dtype=np.float64)

        cum_surv = integrate.cumulative_trapezoid(surv, grid, initial=0.0)

        # Expected remaining service time.
        integral_remaining = cum_surv[-1] - cum_surv[:-1]

        ranks = np.divide(
            integral_remaining,
            surv[:-1],
            out=np.full(n, np.inf),
            where=surv[:-1] > 0
        )
        self.tick_ranks = ranks * TIMESCALE

    def rank(self, active_jobs):
        ran_for = np.fromiter(
            (job.ran_for for job in active_jobs),
            dtype=np.intp,
            count=len(active_jobs)
        )
        return self.tick_ranks[ran_for]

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
    q = Queue(njobs=100000, arrival_rate=arrival_rate, service_dist=service_dist)
    gittins = Gittins(service_dist)
    print("-> Gittins w/ true distribution:")
    start = time.perf_counter()
    q.simulate(gittins)
    print(f"gittins runtime: {time.perf_counter() - start}")
    print("-> Serpt w/ true distribution")
    serpt = Serpt(service_dist)
    start = time.perf_counter()
    q.simulate(serpt)
    print(f"serpt runtime: {time.perf_counter() - start}")
    # print("-> Gittins w/ predicted distribution:")
    # gittins = Gittins(predicted_service_dist)
    # q.simulate(gittins)
    # print("-> Serpt w/ predicted distribution")
    # serpt = Serpt(predicted_service_dist)
    # q.simulate(serpt)

if __name__ == '__main__':
    main()
