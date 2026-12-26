# Additional experiments (run level, system calls on withheld campaigns)

These results support the added analyses in the paper: system calls on a withheld
capture campaign, unnamed malware, identical system-call profiles and programs that
executed very few system calls.

- `metrics/`  output of every run, one file per split seed
- `tables/`   summary tables built from `metrics/`

To repeat the runs, set up the repository and dataset as described in the main README, then:

    S=42,43,44,45,46,47,48,49,50,51
    python src/v3/exp_runlevel.py --task campaign --seeds $S --results-root results/v3_review
    python src/v3/exp_runlevel.py --task campaign --runs executed --groups sys,sar,pcap,all --seeds $S --results-root results/v3_review
    python src/v3/exp_runlevel.py --task all --runs unique --groups sys,sar,pcap --seeds $S --results-root results/v3_review
    python src/v3/exp_runlevel.py --task all --runs executed --groups sys,sar,pcap --seeds $S --results-root results/v3_review
    python src/v3/exp_campaign.py --seeds $S --results-root results/v3_review
    python src/v3/review_answers.py

The last command rebuilds `tables/`.
