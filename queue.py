from abc import ABC, abstractmethod
import numpy as np
import os
import matplotlib.pyplot as plt
from typing import List
from scipy import integrate, stats
from scipy.interpolate import interp1d
from numba import njit
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
import pandas as pd
import multiprocessing as mp

SEED = 0
# Simulate at a higher fidelity
TIMESCALE = 1
# Max job len is 10000 seconds
MAX_JOB_LEN = 10000

plt.rcParams['font.size'] = 18

mixed_colors = {
    "Sept": "green",
    "Serpt": "purple",
    "Gittins": "brown",
    "FCFS": "red",
    "Srpt": "green",
    "MixedGittins": "blue",
    "MixedSerpt": "orange",
}

name_change = {
    "Sept": "CA SEPT",
    "Serpt": "CA SERPT",
    "Gittins": "CA Gittins",
    "FCFS": "FCFS",
    "Srpt": "SRPT",
    "MixedGittins": "CU Gittins",
    "MixedSerpt": "CU SERPT",
}


mixture_weights = [
    (1/3, 1/3, 1/3),
    (0.8, 0.1, 0.1),
    (0.1, 0.8, 0.1),
    (0.1, 0.1, 0.8),
]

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
small_dist = logt(df=3.5, mu=5.7, sigma=0.2)
medium_dist = logt(df=3.5, mu=7, sigma=0.2)
large_dist = logt(df=3.5, mu=8.3, sigma=0.2)
service_dists = [small_dist, medium_dist, large_dist]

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


        idx = first_true(future_ranks > next_job_rank)
        dt = idx if idx < len(future_ranks) else len(future_ranks)
        # print(f"runnign for {dt}")
        return max(1, dt)


@njit
def compute_gittins(surv, cum_surv):
    n = len(surv) - 1
    indices = np.full(n, 1 / np.inf)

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
                indices[i] = max(0.0, 1 / ((y0 - surv[j]) / denominator))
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

class FCFS(SchedulingPolicy):
    def __init__(self, service_dist):
        self.tick_ranks = np.empty(MAX_JOB_LEN)

    def rank(self, active_jobs: List[Job]) -> List[float]:
        job_ids = np.fromiter(
            (job.id for job in active_jobs),
            dtype=np.int32,
            count=len(active_jobs)
        )
        return job_ids

    def rank_values(self, job):
        return job.id

    def time_to_rank_change(self, active_jobs, selected, ranks):
        return np.inf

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

class EmpiricalGittins(SchedulingPolicy):
    def __init__(
        self,
        max_job_len=MAX_JOB_LEN,
        timescale=TIMESCALE,
        update_interval=100,
        min_observations=20
    ):
        self.max_job_len = max_job_len
        self.timescale = timescale
        self.update_interval = update_interval
        self.min_observations = min_observations

        self.tick_ranks = np.zeros(max_job_len + 1, dtype=np.float64)

        self.observations = []
        self.last_update = 0

    def observe(self, job):
        """
        Record a completed job's service time.
        """
        self.observations.append((int(job.service_time), True))

    def observe_censored(self, service_time):
        """
        Optionally record a censored observation.

        service_time is the amount of service received,
        not the job's eventual service requirement.
        """
        self.observations.append((int(service_time), False))

    def estimate_survival(self):
        """
        Kaplan-Meier survival estimator.
        """
        n = self.max_job_len * self.timescale

        surv = np.ones(n + 1, dtype=np.float64)

        if len(self.observations) == 0:
            return surv

        observations = np.asarray(
            self.observations, dtype=np.int64
        )

        durations = observations[:, 0]
        events = observations[:, 1].astype(bool)

        at_risk = len(durations)
        survival = 1.0

        event_times = np.unique(durations[events])

        for t in event_times:
            deaths = np.sum(
                (durations == t) & events
            )

            censored = np.sum(
                (durations == t) & ~events
            )

            survival *= 1.0 - deaths / at_risk

            if t < len(surv):
                surv[t:] = survival

            at_risk -= deaths + censored

        return surv

    def update(self):
        """
        Recompute empirical Gittins indices.
        """
        if len(self.observations) < self.min_observations:
            return

        surv = self.estimate_survival()

        grid = (
            np.arange(len(surv), dtype=np.float64)
            / self.timescale
        )

        cum_surv = integrate.cumulative_trapezoid(
            surv,
            grid,
            initial=0.0
        )

        ranks = compute_gittins(surv, cum_surv)

        self.tick_ranks[:len(ranks)] = ranks

        # Jobs beyond the estimation horizon get the
        # last available rank.
        self.tick_ranks[len(ranks):] = ranks[-1]

        self.last_update = len(self.observations)

    def rank(self, active_jobs):
        if (
            len(self.observations) - self.last_update
            >= self.update_interval
        ):
            self.update()

        ran_for = np.fromiter(
            (job.ran_for for job in active_jobs),
            dtype=np.intp,
            count=len(active_jobs)
        )

        ran_for = np.minimum(
            ran_for, len(self.tick_ranks) - 1
        )

        return self.tick_ranks[ran_for]

    def rank_values(self, job):
        return self.tick_ranks

    def time_to_rank_change(
        self, active_jobs, selected, ranks
    ):
        return super().time_to_rank_change(
            active_jobs, selected, ranks
        )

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

class Sept(SchedulingPolicy):
    def __init__(self, service_dist):
        self.service_dist = service_dist

        # Expected total processing time is constant
        # regardless of attained service.
        mean_service = service_dist.mean() * TIMESCALE

        self.tick_ranks = np.full(MAX_JOB_LEN, mean_service, dtype=np.float64)

    def rank(self, active_jobs: List[Job]) -> List[float]:
        ran_for = np.fromiter(
            (job.ran_for for job in active_jobs),
            dtype=np.intp,
            count=len(active_jobs)
        )

        return self.tick_ranks[ran_for]

    def rank_values(self, job):
        return self.tick_ranks

    def time_to_rank_change(self, active_jobs, selected, rank):
        return np.inf

class Srpt(SchedulingPolicy):
    def __init__(self, service_dist=None):
        pass

    def rank(self, active_jobs: List[Job]) -> List[float]:
        return np.fromiter(
            (job.service_time - job.ran_for for job in active_jobs),
            dtype=np.float64,
            count=len(active_jobs)
        )

    def rank_values(self, job):
        return np.array([job.service_time - job.ran_for])

    def time_to_rank_change(self, active_jobs, selected, ranks):
        return np.inf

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
    def __init__(self, service_dists, accuracy, job_classes, seed=SEED):
        super().__init__(service_dists)
        accuracy = min(accuracy, 1.0)

        nclasses = len(service_dists)
        if nclasses == 1:
            probabilities = np.ones((1, 1))
        else:
            probabilities = np.full((nclasses, nclasses), (1 - accuracy) / (nclasses - 1))
            np.fill_diagonal(probabilities, accuracy)

        rng = np.random.default_rng(seed + 1000)
        self.job_classes = {}
        for job_id in range(len(job_classes)):
            self.job_classes[job_id] = rng.choice(nclasses, p=probabilities[job_classes[job_id], :])

    def predict(self, job):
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
        if self.policy_class is FCFS:
            return np.array([job.id for job in active_jobs])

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

    def time_to_rank_change(self, active_jobs, selected, ranks):
        if self.policy_class is FCFS:
            return np.inf
        return super().time_to_rank_change(active_jobs, selected, ranks)

def service_mixture(njobs, service_dists, weights, seed=SEED):
    rng = np.random.default_rng(seed=seed)

    nclasses = len(service_dists)

    if nclasses == 1:
        classes = np.zeros(njobs, dtype=np.int32)
        service_times = np.maximum(1, np.rint(
            service_dists[0].sample((njobs,), rng=rng) * TIMESCALE
            ).astype(np.int64))
        return classes, service_times

    service_times = np.empty(njobs, dtype=np.int64)
    classes = rng.choice(nclasses, p=weights, size=njobs)

    for i, job_class in enumerate(classes):
        service_times[i] = max(1, int(np.rint(service_dists[job_class].sample(rng=rng) * TIMESCALE)))

    return classes, service_times

# Models M/G/1 queue
class Queue():
    def __init__(self, njobs, load, service_dists, weights, seed=SEED):
        self.njobs = njobs
        self.t = 0
        self.next_job = 0

        # Keep the order of this list stable
        nclasses = len(service_dists)
        weights = np.asarray(weights)

        if np.any(weights < 0) or not np.isclose(weights.sum(), 1.0):
            raise ValueError("Weights must be nonnegative and sum to 1")
        self.weights = weights

        service_mean = sum(w * dist.mean() for w, dist in zip(weights, service_dists))
        arrival_times = stats.expon(scale=service_mean / load).rvs(size=self.njobs, random_state=seed) * TIMESCALE
        arrival_times = np.cumsum(np.rint(arrival_times).astype(int))
        classes, service_times = service_mixture(self.njobs, service_dists, weights, seed=seed)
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


def run_experiment(args):
    load, accuracy, policy_name, njobs, seed, weight_idx = args
    weights = mixture_weights[weight_idx]

    # Generate workload using this seed.
    rng = np.random.default_rng(seed)

    q = Queue(njobs=njobs, load=load, service_dists=service_dists, weights=weights, seed=seed)

    policy_classes = {
        "Gittins": Gittins,
        "Serpt": Serpt,
        "Sept": Sept,
    }

    predictor = AccuracyPredictor(service_dists, accuracy, q.job_list.classes, seed=seed)
    predictor.rng = np.random.default_rng(seed)

    policy = PredictedPolicy(
        service_dists,
        predictor,
        policy_classes[policy_name]
    )

    start = time.perf_counter()
    q.simulate(policy)
    runtime = time.perf_counter() - start

    return {
        "load": load,
        "accuracy": accuracy,
        "policy": policy_name,
        "seed": seed,
        "weight_idx": weight_idx,
        "response_time": np.mean(q.job_list.response_times) / TIMESCALE,
        "runtime": runtime,
        "utilization": load
    }

def run_policy_on_mixed(args):
    load, njobs, seed, policy_name, weight_idx = args
    weights = mixture_weights[weight_idx]

    mixture = stats.Mixture(components=service_dists, weights=weights)

    # Generate workload using this seed.
    rng = np.random.default_rng(seed)

    q = Queue(njobs=njobs, load=load, service_dists=[mixture], weights=[1.0], seed=seed)

    policy_classes = {
        "FCFS": FCFS,
        "Srpt": Srpt,
        "MixedGittins": Gittins,
        "MixedSerpt": Serpt,
        "MixedSept": Sept,
    }

    policy = policy_classes[policy_name](mixture)

    start = time.perf_counter()
    q.simulate(policy)
    runtime = time.perf_counter() - start

    return {
        "load": load,
        "accuracy": 1,
        "policy": policy_name,
        "seed": seed,
        "weight_idx": weight_idx,
        "response_time": np.mean(q.job_list.response_times) / TIMESCALE,
        "runtime": runtime,
        "utilization": load
    }

def plot1(name, summary, accuracies, fixed_load):
    fig, ax = plt.subplots(figsize=(10, 7))

    fixed_load = 0.8

    for policy in ["Sept", "Serpt", "Gittins"]:
        subset = summary[
            (summary["load"] == fixed_load) &
            (summary["policy"] == policy)
        ].sort_values("accuracy")

        ax.plot(
            subset["accuracy"],
            subset["mean_response"],
            # yerr=subset["ci95"],
            # yerr=0,
            color=mixed_colors[policy],
            marker="o",
            linestyle="-",
            # capsize=4,
            linewidth=2,
            markersize=7,
            label=f"{name_change[policy]}"
        )

    # Horizontal benchmark lines from the same summary
    for policy in ["FCFS","MixedSerpt","MixedGittins","Srpt"]:
        benchmark = summary[
            (summary["load"] == fixed_load) &
            (summary["policy"] == policy)
        ].iloc[0]

        mean_response = benchmark["mean_response"]
        ci95 = benchmark["ci95"]

        ax.axhline(
            mean_response,
            color=mixed_colors[policy],
            linestyle="--",
            linewidth=2,
            label=f"{name_change[policy]}"
        )

        # ax.axhspan(
        #     mean_response - ci95,
        #     mean_response + ci95,
        #     color=color,
        #     alpha=0.10
        # )

    ax.set_xlabel("Prediction accuracy (%)")
    ax.set_ylabel("Mean response time (ticks)")

    ax.set_title(
        "Mean Response Time vs Prediction Accuracy\n for CA Schedulers " r"($\rho=0.8$)"
    )

    ax.set_xticks(accuracies)
    ax.grid(alpha=0.3)
    ax.legend()

    fig.tight_layout()
    plt.savefig(f"{name}_class_aware_accuracy.png", dpi=300)
    plt.show()

def plot2(name, summary, accuracies, loads):
    # Plot aggregated response times with confidence intervals.
    fig, ax = plt.subplots(figsize=(13, 8))

    colors = plt.cm.viridis(
        np.linspace(0, 1, len(accuracies) // 2 + 1)
    )

    markers = {
        # "Gittins": "o",
        # "Serpt": "s",
        "Sept": "o",
    }

    for accuracy, color in zip(accuracies[::2], colors):
        for policy, marker in markers.items():
            subset = summary[
                (summary["accuracy"] == accuracy) &
                (summary["policy"] == policy)
            ].sort_values("load")

            ax.plot(
                subset["load"],
                subset["mean_response"],
                # yerr=subset["ci95"],
                # yerr=0,
                color=color,
                marker=marker,
                linestyle="--",
                # capsize=3,
                markersize=5,
                label=f"{name_change[policy]}, acc={accuracy:.1f}"
            )

    for policy in ["FCFS", "MixedSerpt", "MixedGittins", "Srpt"]:
        mixed = summary[summary["policy"] == policy].sort_values("load")

        ax.plot(
            mixed["load"],
            mixed["mean_response"],
            # yerr=mixed["ci95"],
            # yerr=0,
            color=mixed_colors[policy],
            linestyle="-",
            linewidth=2.5,
            # capsize=4,
            markersize=7,
            label=f"{name_change[policy]}"
        )

    ax.set_xlabel(r"Nominal load ($\rho = \lambda E[S]$)")
    ax.set_ylabel("Mean response time (ticks)")
    ax.set_title(f"Mean Response Time vs Load and Prediction Accuracy")

    max_y = max(line.get_ydata()[:-1].max() for line in ax.get_lines())
    ax.set_xticks(loads)
    ax.set_xlim(left=0.15, right=0.95)
    ax.set_ylim(bottom=0, top=max_y * 1.25)
    ax.grid(alpha=0.3)
    ax.legend(ncol=2)

    fig.tight_layout()
    plt.savefig(f"{name}_queue_simulation_results.png", dpi=200)
    plt.show()

def plot3(name, service_dist):
    gittins = Gittins(service_dist)
    serpt = Serpt(service_dist)

    x = np.arange(MAX_JOB_LEN)

    gittins_ranks = gittins.tick_ranks
    serpt_ranks = serpt.tick_ranks

    fig, ax = plt.subplots(figsize=(12, 7))

    ax.plot(
        x,
        serpt_ranks,
        label="SERPT",
        color="red",
        linewidth=2
    )

    ax.plot(
        x,
        gittins_ranks,
        label="Gittins index",
        color="black",
        linewidth=2
    )

    ax.set_xlabel("Attained service time (ticks)")
    ax.set_ylabel("Rank (lower is higher priority)")

    ax.set_title("Gittins Rank vs SERPT Rank")

    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()
    plt.savefig(f"{name}_gittins_vs_serpt.png", dpi=300)
    plt.show()

def plot4(name, policy):
    small_policy = policy(small_dist)
    medium_policy = policy(medium_dist)
    large_policy = policy(large_dist)
    mixed_policy = policy(stats.Mixture(components=service_dists, weights=mixture_weights[0]))
    policies = [small_policy, medium_policy, large_policy, mixed_policy]
    labels = ["Small", "Medium", "Large", "Mixture"]

    x = np.arange(MAX_JOB_LEN)

    fig, ax = plt.subplots(figsize=(12, 7))

    for pol, label in zip(policies, labels):
        ax.plot(
            x,
            pol.tick_ranks,
            label=label,
            #color="red",
            linewidth=5
        )

    ax.set_xlabel("Attained service time (ticks)")
    ax.set_ylabel("Rank (lower is higher priority)")

    ax.set_title(f"Per Distribution {name} Rank")

    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()
    plt.savefig(f"{name}_per_distribution.png", dpi=300)
    plt.show()

def make_key(load, accuracy, policy, seed, weight_idx):
    return (
        round(float(load), 8),
        round(float(accuracy), 8),
        str(policy),
        int(seed),
        int(weight_idx)
    )

def mixture_plot():
    # Evaluation grid
    x = np.linspace(0, MAX_JOB_LEN, 10000)

    # Individual PDFs
    pdfs = [dist.pdf(x) for dist in service_dists]

    # Mixture PDF
    fig, ax = plt.subplots(figsize=(12, 6))

    colors = ["red", "purple", "brown", "pink"]
    labels = ["Equal weights", "Small skewed", "Medium skewed", "Large skewed"]
    for color, label, weight in zip(colors, labels, mixture_weights[:1]):
        mixture = stats.Mixture(components=service_dists, weights=weight)
        mixture_pdf = sum(w * pdf for w, pdf in zip(weight, pdfs))
        ax.plot(x, mixture_pdf, color=color, linewidth=2.5,
                label=label)

    colors = ["blue", "orange", "green"]
    labels = ["Small jobs", "Medium jobs", "Large jobs"]

    for pdf, color, label in zip(pdfs, colors, labels):
        ax.plot(x, pdf, color=color, alpha=0.7,
                linestyle="--", label=label)

    ax.set_xlabel("Service time (ticks)")
    ax.set_ylabel("Probability density")
    ax.set_title("Service Time Distribution: Equal-Weight Mixture")
    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()
    plt.savefig("mixture_pdf.png", dpi=300)
    plt.show()

def main():
    loads = np.round(np.arange(0.2, 1.01, 0.1), decimals=8)
    accuracies = np.round(np.arange(0.5, 1.01, 0.05), decimals=8)

    njobs = 10000
    nseeds = 20
    seeds = list(range(10, 10 + nseeds))

    max_workers = min(8, mp.cpu_count() - 1)

    raw_file = "queue_simulation_raw_cleaned.csv"

    if os.path.exists(raw_file):
        df_existing = pd.read_csv(raw_file)
        results = df_existing.to_dict("records")
        print(f"Loaded {len(results)} existing results.")
    else:
        results = []
        print("No existing results found. Starting fresh.")

    df = pd.DataFrame(results)

    key_cols = ["load", "accuracy", "policy", "seed", "weight_idx"]

    duplicates = df[df.duplicated(key_cols, keep=False)]

    print("Duplicate rows:", len(duplicates))
    print(duplicates.groupby(key_cols).size().sort_values(ascending=False))

    completed = {make_key(row["load"], row["accuracy"], row["policy"], row["seed"], row["weight_idx"]) for row in results}

    prediction_policies = ["Gittins", "Serpt", "Sept"]
    prediction_experiments = [
        (load, accuracy, policy, njobs, seed, weight_idx)
        for weight_idx in range(len(mixture_weights))
        for seed in seeds
        for load in loads
        for accuracy in accuracies
        for policy in prediction_policies
    ]
    prediction_experiments = [x for x in prediction_experiments if make_key(x[0], x[1], x[2], x[4], x[5]) not in completed]

    mixed_policies = ["FCFS", "Srpt", "MixedGittins", "MixedSerpt", "MixedSept"]
    mixed_experiments = [
        (load, njobs, seed, policy, weight_idx)
        for weight_idx in range(len(mixture_weights))
        for seed in seeds
        for load in loads
        for policy in mixed_policies
    ]
    mixed_experiments = [x for x in mixed_experiments if make_key(x[0], 1.0, x[3], x[2], x[4]) not in completed]

    print(f"Total experiments: {len(prediction_experiments) + len(mixed_experiments)}")
    print(f"Number of seeds: {len(seeds)}")
    print(f"Workers: {max_workers}")

    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(run_experiment, args): args for args in prediction_experiments}
        futures.update({executor.submit(run_policy_on_mixed, args): args for args in mixed_experiments})

        for i, future in enumerate(as_completed(futures), 1):
            result = future.result()
            results.append(result)

            pd.DataFrame(results).to_csv(raw_file, index=False)

            print(
                f"[{i}/{len(futures)}] "
                f"Load={result['load']:.2f}, "
                f"Accuracy={result['accuracy']:.1f}, "
                f"Policy={result['policy']}, "
                f"Seed={result['seed']}, "
                f"Response={result['response_time']:.2f}"
            )

    df = pd.DataFrame(results)

    # Save individual experiment results.
    df.to_csv("queue_simulation_raw.csv", index=False)

    # Aggregate across seeds.
    summary = (
        df.groupby(["load", "accuracy", "policy", "weight_idx"])
        .agg(
            mean_response=("response_time", "mean"),
            std_response=("response_time", "std"),
            mean_runtime=("runtime", "mean"),
            mean_utilization=("utilization", "mean"),
            n=("response_time", "count")
        )
        .reset_index()
    )

    # 95% confidence interval using Student's t distribution.
    summary["sem"] = (summary["std_response"] / np.sqrt(summary["n"]))

    summary["ci95"] = (stats.t.ppf(0.975, summary["n"] - 1) * summary["sem"])

    summary.to_csv("queue_simulation_summary.csv", index=False)

    print(
        summary.pivot_table(
            index="load",
            columns=["policy", "accuracy"],
            values="mean_response"
        ).round(2).to_string()
    )

    plot3("small", small_dist)
    plot3("medium", medium_dist)
    plot3("large", large_dist)
    plot3("mixture", stats.Mixture(components=service_dists, weights=mixture_weights[0]))

    mixture_plot()

    plot4("Gittins", Gittins)
    plot4("SERPT", Serpt)
    plot4("SEPT", Sept)

    summary_equal_weights = summary[summary["weight_idx"] == 0].copy()
    plot1("equal_weight", summary_equal_weights, accuracies, fixed_load=0.8)
    plot2("equal_weight", summary_equal_weights, accuracies, loads)

    summary_small_weights = summary[summary["weight_idx"] == 1].copy()
    plot1("small_skew", summary_small_weights, accuracies, fixed_load=0.8)
    plot2("small_skew", summary_small_weights, accuracies, loads)

    summary_medium_weights = summary[summary["weight_idx"] == 2].copy()
    plot1("medium_skew", summary_medium_weights, accuracies, fixed_load=0.8)
    plot2("medium_skew", summary_medium_weights, accuracies, loads)

    summary_large_weights = summary[summary["weight_idx"] == 3].copy()
    plot1("large_skew", summary_large_weights, accuracies, fixed_load=0.8)
    plot2("large_skew", summary_large_weights, accuracies, loads)


if __name__ == '__main__':
    mp.freeze_support()
    main()
