# Data

The experiments use two tables of the homelessness case study, which this repository does **not** redistribute:

| File | Content |
|---|---|
| `BARTprobs.csv` | For each of 13,940 households: the intervention it received (`Original`), the observed outcome (`Outcome`, re-entry within two years), and BART-predicted re-entry probabilities under Emergency Shelter (`ES`), Transitional Housing (`TH`), Rapid Rehousing (`RRH`), and Prevention (`Prev`). |
| `homelessData.csv` | Household attributes used for the six partitions (`Children`, `DisablingCondition`, `Ethnicity`, `Gender`, `PrimaryRace`, `VeteranStatus`) and the entry dates that define the 72 decision windows. |

The counterfactual predictions come from Kube, Das, and Fowler (2019), and the tables are distributed with the GIFF code of Kumar and Yeoh (2026). Get them with

```bash
python scripts/download_data.py
```

This fetches both files from the public GIFF repository at a pinned commit (`YODA-Lab/General-Incentives-based-Framework-for-Fairness@bff4a6a`) into `data/raw/` and checks their SHA-256 hashes (computed after normalizing line endings). `--source <folder>` copies them from a local checkout instead, and the environment variable `SFI_DATA_DIR` points the code at another folder.

If you use these data, cite the original sources:

> Kube, A. R.; Das, S.; and Fowler, P. J. 2019. Allocating Interventions Based on Predicted Outcomes: A Case Study on Homelessness Services. In *Proceedings of the AAAI Conference on Artificial Intelligence*, 33: 622–629.
>
> Kumar, A.; and Yeoh, W. 2026. A General Incentives-Based Framework for Fairness in Multi-agent Resource Allocation. In *Proceedings of the 25th International Conference on Autonomous Agents and Multiagent Systems*, 2638–2646.

The reference table `R^ref` used to score allocations is this model-generated prediction table, not ground truth: outcomes are observed only under the intervention a household actually received.
