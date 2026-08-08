# CyberShield Analytics — Starter Project

A working, minimal version of the pipeline described in your Stage 1 report:
**Big Data log processing (Spark) → ML threat detection (Random Forest) → AI agent
(perceive → reason → act) → live analyst dashboard (Streamlit)**, built on the
NSL-KDD intrusion detection dataset.

## Project structure

```
cybershield/
├── data/
│   ├── KDDTrain+.txt          # raw NSL-KDD training log (downloaded)
│   ├── KDDTest+.txt           # raw NSL-KDD test log (downloaded)
│   ├── train_clean.csv        # output of spark_aggregation.py
│   ├── test_clean.csv         # output of spark_aggregation.py
│   └── alerts_log.csv         # output of agent.py, read by the dashboard
├── models/
│   └── threat_detector.joblib # trained model bundle (model + encoders)
├── src/
│   ├── columns.py             # NSL-KDD schema + attack-category mapping
│   ├── spark_aggregation.py   # Big Data layer: PySpark load/clean/aggregate
│   ├── train_model.py         # ML layer: trains + evaluates Random Forest
│   └── agent.py                # Agent layer: streams logs, classifies, alerts
├── dashboard/
│   └── app.py                 # Streamlit analyst dashboard
├── requirements.txt
└── README.md
```

## How the pieces map to your report

| Report concept | Where it lives |
|---|---|
| Distributed log collection & processing (Hadoop/Spark) | `src/spark_aggregation.py` — loads raw logs into a Spark DataFrame, labels attack categories, runs groupBy/aggregate queries, writes cleaned data |
| ML-based anomaly / threat detection | `src/train_model.py` — Random Forest classifier, chosen per your literature survey (Paper 3) for its accuracy/false-positive tradeoff |
| Real-time detection agent | `src/agent.py` — a perceive → reason → act loop: takes a log row in, classifies it, decides an action (info / low / high priority alert) |
| Interactive dashboard for analysts | `dashboard/app.py` — live KPIs, attack-category charts, alert timeline, top targeted services, recent-alerts table |

## Setup

```bash
cd cybershield
pip install -r requirements.txt
```

(Data is already downloaded into `data/`. If you need to re-download NSL-KDD,
see the links in your Stage 1 References — [1]–[5] cite the general approach;
the dataset itself comes from the NSL-KDD project.)

## Run the full pipeline

```bash
# 1. Big Data layer: clean + aggregate raw logs with Spark
python3 src/spark_aggregation.py

# 2. ML layer: train the Random Forest threat detector
python3 src/train_model.py

# 3. Agent layer: stream logs through the agent and generate alerts
python3 src/agent.py --n 2000

# 4. Dashboard: view live results
streamlit run dashboard/app.py
```

Each step's output feeds the next: Spark produces `train_clean.csv`/`test_clean.csv`,
`train_model.py` produces `threat_detector.joblib`, `agent.py` produces `alerts_log.csv`,
and the dashboard reads `alerts_log.csv`.

## Results from this run

On the NSL-KDD test set (a deliberately hard benchmark that includes attack
types absent from training, which is why R2L recall is low — a limitation your
own literature survey notes too):

- **Accuracy:** 73.7%
- **Precision (weighted):** 78.7%
- **Recall (weighted):** 73.7%
- **False positive rate:** 2.75%

These are legitimate numbers to report and discuss — the low R2L recall is a
great example of the "gaps/challenges" your Stage 1 report already argues for
(models struggle with evolving/rare attack types).

## Extending this for Stage 2/3

- Swap Random Forest for a comparison table (Random Forest vs SVM vs Neural Net) to mirror your literature survey.
- Add a second dataset (e.g. CICIDS2017) to argue generalization beyond NSL-KDD.
- Replace the simulated "streaming" in `agent.py` with an actual socket/Kafka feed for a stronger "real-time" claim.
- Add authentication + role-based views to the dashboard if you want to discuss SOC operations more concretely.
