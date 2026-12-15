from abc import ABC, abstractmethod
import numpy as np
import matplotlib.pyplot as plt
from typing import List
from scipy import integrate, stats
from scipy.interpolate import interp1d
from numba import njit
import time

SEED = 0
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
            rng = np.random.default_rng(SEED)

        q = rng.random(shape)
        return self.icdf(q, df, mu, sigma)

logt = stats.make_distribution(LogT(a=0.0, b=MAX_JOB_LEN))

class JobList():
    def __init__(self, njobs, arrival_times, classes, service_times):
        self.arrival_times = np.asarray(arrival_times, dtype=np.int64)
        self.classes = np.asarray(classes, dtype=np.int32)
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
    def Class(self):
        return self.job_list.classes[self.id]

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

@njit(cache=True)
def first_true(arr):
    for i in range(len(arr)):
        if arr[i]:
            return i
    return len(arr)

class SchedulingPolicy(ABC):
    @abstractmethod
    def rank(self, active_jobs: List[Job]) -> List[float]:
        pass

    @abstractmethod
    def rank_values(self, job):
        pass

    # Returns (job idx, run time)
    def schedule(self, active_jobs: List[Job]):
        if len(active_jobs) == 1:
            return 0, np.inf
        ranks = self.rank(active_jobs)
        selected = int(np.argmin(ranks))
        time_to_run = self.time_to_rank_change(active_jobs, selected, ranks)
        return selected, time_to_run


    def time_to_rank_change(self, active_jobs, selected, ranks):
        if len(active_jobs) <= 1:
            return np.inf

        job = active_jobs[selected]

        ranks = ranks.copy()
        ranks[selected] = np.inf

        next_job_id = active_jobs[np.argmin(ranks)].id
        next_job_rank = np.amin(ranks)

        future_ranks = self.rank_values(active_jobs[selected])[job.ran_for+1:job.service_time+1]
        # print(f"selected {selected}, next job id: {next_job_id} with rank {next_job_rank}")
        # print(future_ranks)
        # print(future_ranks >= next_job_rank)


        idx = first_true(future_ranks >= next_job_rank)
        dt = idx + 1 if idx < len(future_ranks) else len(future_ranks)
        # print(f"runnign for {dt}")
        return dt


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

        self.tick_ranks = compute_gittins(surv, cum_surv)

    def rank(self, active_jobs: List[Job]) -> List[float]:
        ran_for = np.fromiter(
            (job.ran_for for job in active_jobs),
            dtype=np.intp,
            count=len(active_jobs)
        )
        return self.tick_ranks[ran_for]

    def rank_values(self, job):
        return self.tick_ranks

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

    def rank_values(self, job):
        return self.tick_ranks

class Predictor(ABC):
    def __init__(self, service_dists):
        self.service_dists = service_dists

    @abstractmethod
    def predict(self, job: Job):
        pass

class MinEstimatedMeanPredictor(Predictor):
    def __init__(self, service_dists):
        super().__init__(service_dists)
        self.nclasses = len(service_dists)
        grid = np.arange(MAX_JOB_LEN, dtype=np.float64)

        remaining_means = np.empty((self.nclasses, MAX_JOB_LEN), dtype=np.float64)

        for c, dist in enumerate(service_dists):
            surv = np.asarray(dist.ccdf(grid), dtype=np.float64)
            tail_integral = -integrate.cumulative_trapezoid(surv[::-1], grid[::-1], initial=0.0)[::-1]
            remaining_means[c] = np.divide(tail_integral, surv, out=np.full(MAX_JOB_LEN, np.inf), where=surv > 0)

        self.tick_predictions = np.argmin(remaining_means, axis=0).astype(np.int32)

    def predict(self, job):
        return self.tick_predictions[min(job.ran_for, MAX_JOB_LEN - 1)]

class CrossingPdfPredictor(Predictor):
    def __init__(self, service_dists):
        super().__init__(service_dists)
        self.nclasses = len(service_dists)

        if self.nclasses == 0:
            raise ValueError("At least one service distribution is required")

        grid = np.arange(MAX_JOB_LEN)
        pdfs = np.asarray([dist.pdf(grid) for dist in service_dists])
        self.tick_predictions = np.argmax(pdfs, axis=0).astype(np.int32)

    def predict(self, job):
        return self.tick_predictions[min(job.ran_for, MAX_JOB_LEN - 1)]

class AccuracyPredictor(Predictor):
    def __init__(self, service_dists, accuracy):
        super().__init__(service_dists)

        self.nclasses = len(service_dists)
        if self.nclasses == 1:
            self.probabilities = np.ones((1, 1))
        else:
            self.probabilities = np.full((self.nclasses, self.nclasses), (1 - accuracy) / (self.nclasses - 1))
            np.fill_diagonal(self.probabilities, accuracy)
        self.rng = np.random.default_rng(SEED)
        self.job_classes = {}

    def predict(self, job):
        if job.id not in self.job_classes:
            self.job_classes[job.id] = self.rng.choice(self.nclasses, p=self.probabilities[job.Class, :])
        return self.job_classes[job.id]

class PredictedPolicy(SchedulingPolicy):
    def __init__(self, service_dists, predictor: Predictor, policy_class):
        self.service_dists = service_dists
        self.predictor = predictor
        self.policy_class = policy_class

        policies = [policy_class(service_dist) for service_dist in service_dists]
        self.policy_ranks = [policy.tick_ranks for policy in policies]
        self.combined_rank_values = np.empty(MAX_JOB_LEN)

        if not isinstance(self.predictor, AccuracyPredictor):
            for c, policy_ranks in enumerate(self.policy_ranks):
                mask = predictor.tick_predictions == c
                self.combined_rank_values[mask] = policy_ranks[mask]

    def rank(self, active_jobs: List[Job]) -> List[float]:
        predicted_classes = np.fromiter(
            (self.predictor.predict(job) for job in active_jobs),
            dtype=np.int32,
            count=len(active_jobs)
        )

        ran_for = np.fromiter(
            (job.ran_for for job in active_jobs),
            dtype=np.intp,
            count=len(active_jobs)
        )
        ranks = np.empty(len(active_jobs), dtype=np.float64)
        for c, policy_ranks in enumerate(self.policy_ranks):
            mask = predicted_classes == c
            ranks[mask] = policy_ranks[ran_for[mask]]

        return ranks

    def rank_values(self, job):
        if isinstance(self.predictor, AccuracyPredictor):
            predicted_class = self.predictor.predict(job)
            return self.policy_ranks[predicted_class]

        return self.combined_rank_values

def nonstationary_service_mixture(arrival_times, service_dists):
    rng = np.random.default_rng(seed=SEED)

    period_mu = 100
    period_sigma = .1

    nclasses = len(service_dists)
    njobs = len(arrival_times)

    if nclasses == 1:
        classes = np.zeros(njobs, dtype=np.int32)
        service_times = np.rint(
            service_dists[0].sample((njobs,), rng=rng) * TIMESCALE
        ).astype(np.int64)
        return classes, service_times

    classes = np.empty(njobs, dtype=np.int32)
    service_times = np.empty(njobs, dtype=np.int64)

    weights = np.full(nclasses, 1.0 / nclasses)
    weight_shift = 0.05
    next_change = rng.normal(period_mu, period_sigma)

    for i, arrival_time in enumerate(arrival_times):
        # Apply all distribution changes that occurred before this arrival.
        while arrival_time >= next_change:
            favored_class = rng.integers(nclasses)

            # Shift probability mass toward the favored class.
            weights *= 1.0 - weight_shift
            weights[favored_class] += weight_shift

            # Schedule the next change.
            next_change += max(1.0, rng.normal(period_mu, period_sigma))

        # Sample the job's class.
        job_class = rng.choice(nclasses, p=weights)

        classes[i] = job_class

        # Sample its service time.
        service_times[i] = max(1, int(np.rint(service_dists[job_class].sample(rng=rng) * TIMESCALE)))

    return classes, service_times

# Models M/G/1 queue
class Queue():
    def __init__(self, njobs, arrival_rate, service_dists):
        self.njobs = njobs
        self.t = 0
        self.next_job = 0

        # Keep the order of this list stable
        arrival_times = stats.expon(scale=1 / arrival_rate).rvs(size=self.njobs, random_state=SEED) * TIMESCALE
        arrival_times = np.cumsum(np.rint(arrival_times).astype(int))
        classes, service_times = nonstationary_service_mixture(arrival_times, service_dists)
        self.job_list = JobList(self.njobs, arrival_times, classes, service_times)
        self.jobs = [Job(self.job_list, i) for i in range(self.njobs)]

        self.active_jobs = []
        self.completed_jobs = []

    def simulate(self, policy: SchedulingPolicy):
        self.t = 0
        self.next_job = 0

        self.active_jobs = []
        self.completed_jobs = []
        self.job_list.reset()

        print("Starting simulation!")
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
            # print(f"arrival t={self.t}!")
            self.active_jobs.append(self.jobs[self.next_job])
            self.next_job += 1

        if len(self.active_jobs) > 0:
            index, time_to_rank_change = policy.schedule(self.active_jobs)
            job = self.active_jobs[index]

            time_to_next_arrival = np.inf
            if self.next_job < self.njobs:
                time_to_next_arrival = self.jobs[self.next_job].arrival_time - self.t

            time_to_completion = job.service_time - job.ran_for

            # time_to_rank_change = policy.time_to_rank_change(self.active_jobs, index)

            dt = int(min(time_to_next_arrival, time_to_completion, time_to_rank_change))

            job.run(self.t, dt)

            if job.completed:
                self.completed_jobs.append(self.active_jobs[index])
                # Swap index to end and pop
                self.active_jobs[index] = self.active_jobs[-1]
                self.active_jobs.pop()
                # if len(self.completed_jobs) and len(self.completed_jobs) % 1000 == 0:
                #     print(f"{len(self.completed_jobs)} jobs completed")

            assert dt > 0, (
                f"Invalid dt={dt}, t={self.t}, "
                f"job={job.id}, ran_for={job.ran_for}"
            )

            self.t += dt

def main():
    small_dist = logt(df=3.5, mu=5.7, sigma=0.2)
    medium_dist = logt(df=3.5, mu=7, sigma=0.2)
    large_dist = logt(df=3.5, mu=8.3, sigma=0.2)
    service_dists = [small_dist, medium_dist, large_dist]

    # arrival_rates = [x / 10 for x in range(10)]

    arrival_rate = .1 / small_dist.mean()
    print(arrival_rate)
    q = Queue(njobs=10000, arrival_rate=arrival_rate, service_dists=service_dists)
    predictors = [MinEstimatedMeanPredictor(service_dists), CrossingPdfPredictor(service_dists), AccuracyPredictor(service_dists, 0.8)]
    policies = [PredictedPolicy(service_dists, p, s) for p in predictors for s in [Gittins, Serpt]]
    for policy in policies:
        print(f"-> Simulating {policy.predictor.__class__.__name__}, {policy.policy_class.__name__}:")
        start = time.perf_counter()
        q.simulate(policy)
        print(f"Runtime: {time.perf_counter() - start}")
    # gittins = Gittins(service_dist)
    # print("-> Gittins w/ true distribution:")
    # start = time.perf_counter()
    # q.simulate(gittins)
    # print(f"gittins runtime: {time.perf_counter() - start}")
    # print("-> Serpt w/ true distribution")
    # serpt = Serpt(service_dist)
    # start = time.perf_counter()
    # q.simulate(serpt)
    # print(f"serpt runtime: {time.perf_counter() - start}")
    # print("-> Gittins w/ predicted distribution:")
    # gittins = Gittins(predicted_service_dist)
    # q.simulate(gittins)
    # print("-> Serpt w/ predicted distribution")
    # serpt = Serpt(predicted_service_dist)
    # q.simulate(serpt)

if __name__ == '__main__':
    main()
