# PRD: Early battery anomaly and SoH prediction pipeline

Dec 15, 2026 · Anbu Arasan

## Summary and problem

We will build a lightweight software pipeline that flags cell drift and abnormal temperature rise, and estimates State of Health (SoH), before static BMS limits trip. It reads voltage, current and surface temperature over many charge-discharge cycles.

Conventional BMS protection relies on fixed voltage and temperature cutoffs. These react to limit violations, not trends, so slow degradation can go unnoticed until a cell is already badly damaged or heating dangerously.

The pipeline is an advisory early-warning layer. It does not replace hardware protection or certified safety functions.

## Goals, non-goals and users

Goals for the first release (v1):

- Estimate SoH (present capacity as a share of rated capacity) after each usable cycle.
- Detect a cell drifting from its own history or from its peers.
- Detect temperature rise that current and ambient conditions do not explain.
- Alert earlier than a static-threshold baseline, with few false alarms.

Out of scope for v1:

- Controlling contactors, charging current or cell balancing
- Guaranteeing prediction of sudden failures, such as an instant internal short
- Chemistries other than lithium-ion
- Safety certification

| User | Need |
| --- | --- |
| BMS or firmware engineer | A model and feature set that fit the target hardware |
| Battery test engineer | Replay of cycling logs with explained anomalies |
| Fleet or pack operator | Clear alerts that say which cell, how severe and why |

## Data requirements

Public cycling data can support SoH and drift work, but not proof of early thermal runaway warning. That needs controlled fault tests.

Inputs per cell are timestamp, cycle number, voltage, current, surface temperature and ambient temperature. The proposed minimum sampling rate is 1 Hz during operation. Where ambient temperature is missing, the pipeline records that and lowers thermal alert confidence.

| Dataset | What it offers | Limit |
| --- | --- | --- |
| [NASA PCoE aging data](https://catalog.data.gov/dataset/li-ion-battery-aging-datasets) | 18650 cells cycled to 30% capacity fade, with voltage, current and temperature | Aging tests, not thermal failures |
| [Severson et al.](https://www.doi.org/10.1038/S41560-019-0356-8) | 124 LFP cells, about 150 to 2,300 cycles of life | One cell model under laboratory fast charging |
| [Battery Failure Databank](https://ntrs.nasa.gov/citations/20205010312) | Thermal runaway results from abuse tests | No gradual drift over service life |
| Own bench tests (to be collected) | Target cell, plus safely induced faults such as added resistance or restricted cooling | Needs a lab and a safety review |

Data must be split by cell, so no cell appears in both training and test sets.

## Pipeline and functional requirements

Three small models share one feature pipeline, and their outputs are combined before anyone is alerted.

```mermaid
flowchart TD
    S["Cell sensors: voltage, current, temperature"] --> V["Validate and segment; extract features"]
    S --> H["Hardware protection: static cutoffs, unchanged"]
    V --> A["SoH estimator: capacity and trend"]
    V --> B["Drift detector: own history and peers"]
    V --> C["Thermal residual: measured vs expected"]
    A --> L["Alert logic: persistence checks and severity"]
    B --> L
    C --> L
    L --> O["Advisory output: cell, severity, reason, confidence"]
```

| ID | Requirement | Priority |
| --- | --- | --- |
| FR1 | Ingest logs and live streams; reject or flag missing, stuck or out-of-range readings | Must |
| FR2 | Extract per-cycle features: capacity, internal resistance proxy, voltage curve shape (incremental capacity), charge time, temperature rise | Must |
| FR3 | Report SoH with an uncertainty range; mark it unavailable when a cycle is too partial | Must |
| FR4 | Detect drift against each cell's early-life baseline and against neighbouring cells | Must |
| FR5 | Predict expected temperature from current, ambient and recent history; score the excess and its rate | Must |
| FR6 | Raise Watch, Warning or Critical alerts, each naming the signals behind it | Must |
| FR7 | Replay historical logs and compare alert times with the static-threshold baseline | Must |
| FR8 | Dashboard of SoH trends and alert history | Should |
| FR9 | Predict remaining useful life | Could |

Start with simple models: gradient-boosted trees or linear regression for SoH, and statistical residual tests for anomalies. Use a small neural network only if it clearly beats them on held-out cells.

## Success metrics and validation

v1 succeeds if it warns earlier than static cutoffs on unseen cells without flooding users with false alarms. All targets below are proposed and should be reset after baseline results.

| Metric | Proposed target |
| --- | --- |
| SoH mean absolute error, unseen cells | 2 percentage points or less |
| Induced thermal faults detected | 90% or more |
| Median warning lead over static temperature cutoff | 5 minutes or more |
| Drifting cells flagged before 80% SoH | 80% or more |
| False Warning or Critical alerts | Fewer than 1 per 100 healthy cell-cycles |

The lead-time target applies to gradually developing faults, not sudden shorts. Test across temperatures, load profiles and at least one dataset not used in training.

## Non-functional and safety requirements

The pipeline must run on modest hardware and fail without weakening existing protection. The resource limits assume a Cortex-M4-class microcontroller.

- **Footprint:** model files of 200 KB or less and working memory of 64 KB or less
- **Latency:** thermal score within 1 second of a new sample; SoH within 5 seconds of a cycle ending
- **Independence:** no ability to disable or loosen hardware cutoffs
- **Failure behaviour:** report itself unavailable on bad data or a software fault, never report a false healthy state
- **Traceability:** log model version, inputs and reason for every alert
- **Security:** signed model updates and encrypted telemetry where data leaves the device

## Milestones, risks and open questions

The proposed plan is 16 weeks, assuming a small team and access to a test bench by week 9.

| Weeks | Milestone | Exit criterion |
| --- | --- | --- |
| 1–3 | Data ingestion and static-threshold baseline | Public datasets replay end to end |
| 4–8 | SoH estimator and drift detector | SoH error measured on unseen cells |
| 9–12 | Thermal residual model and bench fault tests | Safety review passed, lead time measured |
| 13–16 | Embedded port, dashboard and validation report | Resource and metric targets assessed |

| Risk | Mitigation |
| --- | --- |
| Models trained on lab cells fail on the target pack | Calibrate on each cell's early cycles; test across datasets |
| Surface temperature lags internal temperature | Use rate of rise and electrical features together; state the limit to users |
| Too few real fault examples | Induce safe faults; treat simulated faults as supporting evidence only |
| False alarms erode trust | Require persistence across samples or cycles before escalating |

Open questions:

- Which cell chemistry, format and pack layout is the target?
- Must inference run on the BMS, a gateway or in the cloud?
- Which application comes first: electric vehicles, stationary storage or devices?
- What static thresholds should the baseline use?
- Which safety standards will apply if this moves beyond advisory use?
