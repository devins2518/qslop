% Monte Carlo comparison of preemptive Gittins and SERPT scheduling.
% Simulation using monte carlo to compare Gittins scheduling, with SERPT
% clear; close all;
% rng(547, 'twister');

% number of jobs to run for monte carlo
njobs = 1;
% time interval << typical service times
dt = 0.02;
arrivalRates = (0.9:0.01:0.95).';

% previewDistributionOnly = true;
% if previewDistributionOnly
%     [~, ~, ~, serviceSlots] = makeJobs(njobs, dt);
%     serviceTimes = dt * serviceSlots;
%     [tailTimes, ~, group] = unique(serviceTimes);
%     tailProbability = flipud(cumsum(flipud(accumarray(group, 1)))) / njobs;
% 
%     figure('Name', 'Job service-time distribution');
%     tiledlayout(1, 2);
%     nexttile;
%     histogram(serviceTimes, 'BinEdges', 0:0.04:4);
%     xlim([0, 4]);
%     xlabel('Service time');
%     ylabel('Job count');
%     title('Service times up to 4');
%     grid on;
% 
%     nexttile;
%     loglog(tailTimes, tailProbability, 'LineWidth', 1.5);
%     xlabel('Service time t');
%     ylabel('Fraction of jobs with service time "65 t');
%     title('Empirical tail');
%     grid on;
%     return;
% end

% average vibecoded assertion insertion
assert(all(arrivalRates * dt > 0 & arrivalRates * dt < 1), ...
    'Each Bernoulli arrival probability must lie strictly between zero and one.');

numRates = numel(arrivalRates);
meanService = zeros(numRates, 1);
meanInSystem = zeros(numRates, 2);
throughput = zeros(numRates, 2);
meanSojourn = zeros(numRates, 2);

% For increasing arrival rates {
for rateIndex = 1:numRates
    arrivalProbability = arrivalRates(rateIndex) * dt;
    % Do a coin flip to determine whether a new job arrives
    % Geometric gaps skip failed Bernoulli trials, including idle slots.
    gaps = 1 + floor(log1p(-rand(njobs, 1)) / log1p(-arrivalProbability));
    arrivalSlots = cumsum(gaps) - 1;
    [weights, mu, sigma, serviceSlots] = makeJobs(njobs, dt);
    % compute the average service time across all jobs
    meanService(rateIndex) = dt * mean(serviceSlots);

    for policy = 1:2
        [meanInSystem(rateIndex, policy), throughput(rateIndex, policy), direct] = ...
            simulateQueue(arrivalSlots, serviceSlots, weights, mu, sigma, dt, policy);
        % Use little's law to compute the average time in the system
        meanSojourn(rateIndex, policy) = ...
            meanInSystem(rateIndex, policy) / throughput(rateIndex, policy);
        % what is it with these goofy ahh assertions
        assert(abs(meanSojourn(rateIndex, policy) - direct) < 1e-10 * max(1, direct), ...
            'Little''s law and the direct sojourn calculation disagree.');
    end
end

results = table(arrivalRates, meanService, arrivalRates .* meanService, ...
    meanInSystem(:, 1), meanInSystem(:, 2), throughput(:, 1), throughput(:, 2), ...
    meanSojourn(:, 1), meanSojourn(:, 2), ...
    'VariableNames', {'ArrivalRate', 'MeanService', 'EstimatedLoad', ...
    'GittinsMeanJobs', 'SERPTMeanJobs', 'GittinsThroughput', 'SERPTThroughput', ...
    'GittinsMeanSojourn', 'SERPTMeanSojourn'});
disp(results);

figure('Name', 'Gittins versus SERPT');
plot(arrivalRates, meanSojourn(:,1), 'o-', 'LineWidth', 1.5);
hold on;
plot(arrivalRates, meanSojourn(:,2), 'o-', 'LineWidth', 1.5);
xlabel('Arrival rate (jobs per unit time)');
ylabel('Mean time in system');
legend('Gittins', 'SERPT', 'Location', 'northwest');
grid on;

function [weights, mu, sigma, serviceSlots] = makeJobs(njobs, dt)
    % draw a random distribution such that its pdf is given by 
    % p1*f_{norm, mu1, sigsq1}(x) + p2*f_{norm, mu2, sigsq2}(x) + p3*f_{lognorm, mu3, sigsq3} (x)
    % where p1, p2, and p3 form the three-weight simplex, and f_{norm, x, x} is the
    % normal pdf and f_{lognorm, x, x} is the lognormal pdf
    % mus and sigsqs are drawn from six different uniform distributions
    % The normal components average 45% each and the lognormal averages 10%.
    tailWeight = 0.30 + 0.30 * rand(njobs, 1);
    normalSplit = 0.10 + 0.20 * rand(njobs, 1);
    weights = [(1 - tailWeight) .* normalSplit, ...
        (1 - tailWeight) .* (1 - normalSplit), tailWeight];
    % Uniform parameter draws. Column three uses lognormal log-space units.
    mu = [0.55, 2.10, -0.5] + rand(njobs, 3) .* [0.30, 0.30, 0.30];
    sigma = [0.07, 0.13, 1.55] + rand(njobs, 3) .* [0.1, 0.1, 0.3];

    % draw a realization from this distribution for the service time }
    component = 1 + sum(rand(njobs, 1) > cumsum(weights(:, 1:2), 2), 2); % randomly pick one of the distributions
    selected = sub2ind(size(mu), (1:njobs).', component);
    draws = mu(selected) + sigma(selected) .* randn(njobs, 1);
    isLognormal = component == 3;
    draws(isLognormal) = exp(draws(isLognormal)); % if the job is from the lognormal distribution

    % Truncate the normal components at zero while preserving mixture weights.
    redraw = ~isLognormal & draws <= 0;
    while any(redraw)
        indices = selected(redraw);
        draws(redraw) = mu(indices) + sigma(indices) .* randn(nnz(redraw), 1);
        redraw = ~isLognormal & draws <= 0;
    end
    serviceSlots = max(1, ceil(draws / dt));
    
    xs = 0:0.01:10;
    plot(xs, weights(1,1)* normpdf(xs, mu(1,1), sigma(1,1)) + weights(1,2) * normpdf(xs, mu(1,2), sigma(1,2)) + weights(1,3)*lognpdf(xs, mu(1,3), sigma(1,3)));
end

function [meanJobs, completedRate, directSojourn] = simulateQueue( ...
        arrivals, serviceSlots, weights, mu, sigma, dt, policy)
    njobs = numel(arrivals);
    age = zeros(njobs, 1);
    ranks = zeros(njobs, 1);
    survival = cell(njobs, 1);
    active = [];
    nextArrival = 1;
    slot = 0;
    jobSlots = 0;
    sojournSlots = 0;

    % Gittins simulation only structure
    % terminate if njobs have completed
    % At every time step {
    while nextArrival <= njobs || ~isempty(active)
        if isempty(active)
            slot = arrivals(nextArrival);
        end
        if nextArrival <= njobs && arrivals(nextArrival) == slot
            job = nextArrival;
            active(end + 1) = job;
            % save the parameters of this distribution for each job
            survival{job} = survivalGrid(0, weights(job, :), mu(job, :), sigma(job, :), dt);
            ranks(job) = schedulingRank(survival{job}, 0, dt, policy);
            nextArrival = nextArrival + 1;
        end

        % for every job {
        % using it's job distribution, compute the gittins index for the next time
        % step using the conditional distribution}
        % Arrival order breaks rank ties. Only the running job's age changes.
        [~, position] = min(ranks(active));
        job = active(position);
        jobSlots = jobSlots + numel(active);
        % run that job for the next time step, keeping track of how long it has
        % been run for
        age(job) = age(job) + 1;
        slot = slot + 1;
        % if the job terminates, remove the job from those "currently in
        % consideration"
        if age(job) == serviceSlots(job)
            sojournSlots = sojournSlots + slot - arrivals(job);
            active(position) = [];
        else
            if age(job) >= numel(survival{job}) - 1
                survival{job} = survivalGrid(age(job), weights(job, :), ...
                    mu(job, :), sigma(job, :), dt);
            end
            ranks(job) = schedulingRank(survival{job}, age(job), dt, policy);
        end
    end

    % } end all timesteps
    % Observe the full cohort from time zero through the final departure.
    meanJobs = jobSlots / slot;
    completedRate = njobs / (slot * dt);
    directSojourn = sojournSlots * dt / njobs;
end

function survival = survivalGrid(age, weights, mu, sigma, dt)
    % The initial grid reaches at least eight standard deviations into each
    % tail. Extend it if an unfinished job reaches the end.
    tailTime = max([mu(1:2) + 8 * sigma(1:2), exp(mu(3) + 8 * sigma(3))]);
    lastSlot = age + ceil(tailTime / dt);
    times = (0:lastSlot).' * dt;
    upperNormal = @(z) 0.5 * erfc(z / sqrt(2));
    normalSurvival = upperNormal((times - mu(1:2)) ./ sigma(1:2)) ...
        ./ upperNormal(-mu(1:2) ./ sigma(1:2));
    lognormalSurvival = upperNormal((log(times) - mu(3)) / sigma(3));
    survival = [normalSurvival, lognormalSurvival] * weights.';
    survival(1) = 1;
end

function rank = schedulingRank(survival, age, dt, policy)
    % S(k) = P(serviceSlots > k). Conditional expectations use S(age)
    % as their normalizer. It cancels in the Gittins rank ratio.
    remainingSurvival = survival(age + 1:end);
    work = dt * cumsum(remainingSurvival);
    if policy == 1
        % Minimize expected work / completion probability over slot horizons.
        completion = remainingSurvival(1) - remainingSurvival(2:end);
        valid = completion > 0;
        finiteWork = work(1:end - 1);
        rank = min([finiteWork(valid) ./ completion(valid); ...
            work(end) / remainingSurvival(1)]);
    else
        rank = work(end) / remainingSurvival(1);
    end
end
