# AWS

- Region: us-east-1 (EC2 and S3 in the same region)
- Bucket: `sharp-repair-559169202307` — export as `SHARP_BUCKET` (bootstrap writes it to `~/.sharp_env`)
- Instance: g6.xlarge (1× L4, 24 GB) for baseline; g6e.xlarge (L40S) only if diffusion OOMs
- Launch template `sharp-g6`: Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 24.04) 20261117
  (`ami-032f90794e9cc5df4`), 400 GB gp3, key pair `10623_key`, security group `sharp-ssh`
  (port 22 from one IP), instance profile `sharp-repair-ec2` (bucket read/write), IMDSv2, tag
  `project=sharp-repair`
- Idle stop: CloudWatch alarm `sharp-baseline-idle-stop` stops the instance after 60 min of
  average CPU < 3%. It is per instance, so recreate it for a new instance.
- Budget alerts at 50% / 80%: _TODO_

## Bootstrap

```bash
# from the laptop: launch, then copy the repo (or set REPO_URL and let bootstrap clone it)
aws ec2 run-instances --launch-template LaunchTemplateName=sharp-g6,Version='$Latest' ...
# on the instance
export BUCKET=s3://sharp-repair-559169202307
bash scripts/aws/bootstrap.sh 2>&1 | tee ~/bootstrap.log
source ~/.sharp_env && source ~/venvs/sharp/bin/activate
```

Ubuntu's `~/.bashrc` returns early in non-interactive shells, so the env lives in `~/.sharp_env`
(sourced from `~/.bashrc`); source it explicitly in `ssh host '...'` one-liners and tmux jobs.

| Item | Value (2026-11-18) |
|---|---|
| GPU / driver | NVIDIA L4, 595.112.07, CUDA toolkit 12.8 (`CUDA_HOME`) |
| torch | 2.8.0+cu128, `cuda.is_available()` True |
| Checkpoint sha256 | `94211a75198c47f61fca7d739ba08a215418d8d398d48fddf023baccc24f073d` |
| Bootstrap wall time, fresh instance | 6 min 26 s (of which gsplat compile 243 s) |
| Bootstrap re-run | 6 s |

## Working habits

VS Code Remote-SSH, long jobs in `tmux`, `bash scripts/aws/sync_up.sh` after every run, stop the instance at end of day.

## Smoke test

`run_sharp.py smoke` on T&T Ignatius `000100.jpg` (979×543, f = 579.71 px):

| Step | Wall-clock | GPU memory |
|---|---|---|
| Checkpoint load | 9.3 s | |
| SHARP predict (1 image), cold / warm | 7.55 s / 5.56 s | 7.46 GB peak |
| gsplat render (1 view), first / warm | 0.40 s / 0.008 s | |
| `sharp predict --render` CLI, 1 image incl. video | 26.5 s | |

- 1,179,648 Gaussians; PLY 66 MB
- Identity re-render PSNR vs input: 34.1 dB (colour handling correct)
- Median rendered depth 6.09 m vs 6.70 m median metric COLMAP depth for the same frame
