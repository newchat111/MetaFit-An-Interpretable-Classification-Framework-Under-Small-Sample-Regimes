# MetaFit experiments

We only included datasets from UCI Machine Learning Repository and excluded datasets from PhysioNet. This is because PhysioNet datasets have restricted access. We will supply the experiment codes for running MetaFit on PhyioNet datasets upon reasonable request.

## Estimated token usage

- [No feedback](scripts/no_feedback/no_feedback.sh) (approximately 12.52 million tokens): 63 training runs.
- [No metadata](scripts/no_meta/no_meta.sh) (approximately 10.62 million tokens): 63 training runs.
- [No metadata or feedback](scripts/no_meta_feedback/no_meta_feedback.sh) (approximately 9.01 million tokens): 63 training runs.
- [Number of few-shot examples](scripts/num_shots/run_num_shots.sh) (approximately 70.89 million tokens): 315 training runs.
- [Scalability](scripts/scalability/run_scalability.sh) (approximately 16.02 million tokens): 63 training runs.
- [Number of feedback examples](scripts/feedback_number/run_feedback_number.sh) (approximately 126.85 million tokens): 504 training runs.

**All experiments (approximately 245.90 million tokens)**

## To run experiment on main performance across all datasets, run

```bash
export my_OPENAI_API_KEY="<your-api-key>" #obtain this api key from https://platform.deepseek.com/api_keys
```

Open [run_scalability.sh](scripts/scalability/run_scalability.sh).

```bash
exp/scripts/scalability/run_scalability.sh
```

## To run ablation analysis, run
[no_feedback.sh](scripts/no_feedback/no_feedback.sh) sets maximum number of feedbacks to 0

[no_meta.sh](scripts/no_meta/no_meta.sh) suppresses metadata, including feature names.

[no_meta_feedback.sh](scripts/no_meta_feedback/no_meta_feedback.sh) removes both feedback and metadata

```bash
exp/scripts/no_feedback/no_feedback.sh

exp/scripts/no_meta/no_meta.sh

exp/scripts/no_meta_feedback/no_meta_feedback.sh
```

## To run sensitivity analysis, run
[run_num_shots.sh](scripts/num_shots/run_num_shots.sh) is a sensitivity analysis for number of shots

[run_feedback_number.sh](scripts/feedback_number/run_feedback_number.sh) is a sensitivity analysis for maximum number of feedbacks


```bash
exp/scripts/num_shots/run_num_shots.sh

exp/scripts/feedback_number/run_feedback_number.sh
```
