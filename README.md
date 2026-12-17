# Classifier-Assisted Predictors for M/G/1

This repository provides the code used to simulate CA scheduling policies and generate figures for our report. This code was heavily AI-assisted.

The `SchedulingPolicy` class defines an abstract scheduling policy which the `FCFS`, `Gittins`, `Serpt`, `Srpt`, and `PredictedPolicy` implement. The `PredictedPolicy` combines a CU policy with the `AccuracyPredictor` which predictions with a fixed accuracy for each class. The `run_experiment` and `run_policy_on_mixed` functions run a queue with varying load, accuracies, policies, and mixture weights. The results are compiled in the `queue_simulation_raw_cleaned.csv` file. Any missing results are recomputed. After collecting all the results, the `plot*` functions plot the figures shown in the report.
