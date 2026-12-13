# Can a world model read web mechanics from silk protein sequence?

![Overview: spidroin sequences pass through frozen ESM-2 to an 8-number material input for a latent world model, whose predictions are scored against a simulator built from measured silk properties. Result panel: first-break error on 15 unseen species for three experiments.](results/updated_overview.png)

Each species' spidroin sequences become an 8-number material input, and the world model uses it to predict, from the moment a mass lands, how the web deforms and when the first thread breaks. The predictions are scored against a simulator driven by the species' measured silk properties, on 15 species never seen in training, beside a shuffled control and an oracle that is given the true thread law.

## The question

Can a world model, given nothing about a spider's silk except its protein sequence, predict how a web of that silk deforms and first tears under impact, for species it has never seen?
I tested it on 15 species held out of training entirely, each time against a control model fed the same sequence embeddings shuffled across species.

## What this is

A short sprint done out of curiosity. It is not a polished study. See [Why the result isn't better](#why-the-result-isnt-better) below.

## Why I thought this might work

Protein models get used to predict what a protein will do, and almost nobody checks whether their representations carry physical behaviour or just evolutionary pattern. The two look identical on most benchmarks, because related proteins behave alike and standard splits let relatives sit on both sides.

Spider silk seemed like a clean place to separate them. The silkome tables give measured mechanical properties and sequences for 189 species in the MaSp table and 224 in the full one. That is enough species to hold some out entirely, and the properties are physical rather than assay-defined.

## What I predicted

I predicted that a latent dynamics model conditioned only on a species' spidroin sequence would predict how a web of that silk deforms and first tears, zero-shot, on species never seen in training. Because a sequence model could also win by memorising which species is which, I compared it against a control that gets the same inputs shuffled across species, so that only the sequence content differs.

I fixed what would count as success before running anything. Every sequence-arm seed had to beat every shuffled-control seed on all three metrics, measured on the held-out species:

- first-break timing error, in ms, over the held-out rollouts that break
- node position error, averaged over the open-loop trajectory from 5 to 55 ms, as a fraction of the web radius
- thread strain error, averaged over the same trajectory, on intact threads

A win on one or two metrics would not count.

## The setup

**Simulator.** A mass-spring orb web with 117 nodes and 231 threads. Each thread follows a bilinear, tension-only law with permanent rupture. The four law parameters are derived from measured dragline properties: modulus, strength, extensibility and toughness. The conversion is in `src/materials.py`, and its toughness error is listed under [Why the result isn't better](#why-the-result-isnt-better). A mass lands on the web, and the simulator records 120 frames, 0.5 ms apart.

![A 0.287 g mass dropped on an Araneus amabilis orb web, at contact, just before the first thread breaks and after six threads have broken](results/web_overview.png)

Simulator frames, not model predictions: a 0.287 g mass dropped from 10 cm onto node 18 of a web spun from the silk of *Araneus amabilis*, a species no model in this repository was trained on. The inset is that silk's law, E<sub>1</sub> 6.17 GPa, yield strain ε<sub>y</sub> 0.0373, E<sub>2</sub> 3.14 GPa and failure strain ε<sub>f</sub> 0.257, shaded over the strains the threads reach in this drop.

**Model.** A JEPA-style latent dynamics model:

- a state encoder
- a residual latent transition, trained against a stop-gradient target
- two heads, one for node positions and one for time to first break

It steps 5 ms at a time and rolls open-loop from contact. The sequence arm has 951,513 parameters. It is not Dreamer-style: there is no reward, no policy and no decoder for the full observation. The only decoding loss is the node-position head.

**Information flow.**

1. The species' spidroin sequences go into frozen ESM-2 (8M).
2. Each embedding is mean-pooled over residues, then averaged across the species' sequences, giving a 320-d vector.
3. A linear layer projects it to an 8-d vector.
4. A small material encoder maps that to 16-d, and the result enters the latent transition at every step.

That 8-d vector is the model's only knowledge of what the web is made of.

**Controls.**

- **Shuffled arm.** It receives the same vectors, deranged across training species. Deranging rather than zeroing keeps per-species identity and destroys only the sequence content.
- **Oracle arm.** It is given the true four law parameters instead of the sequence.

The held-out split is by species: no species, property tuple or sequence crosses it.

### Model specification

Read from `src/model.py`, `src/train.py`, `run_experiment.py` and the `training` entries of `results/exp*/results.json`.

- **Latent.** State latent 96-d, material latent 16-d, hidden width 256.
- **State encoder.** 3 linear layers, 933 → 512 → 256 → 96, GELU between them. The 933 inputs per frame are the positions and velocities of the 117 nodes and the strain of the 231 threads, with broken threads' strain set to 0.
- **Material path.** Linear 320 → 8, then the material encoder: 2 linear layers, 8 → 32 → 16, GELU between them. The oracle arm and both experiment 2 arms take a 4-d input, so their first layer is Linear 4 → 8.
- **Transition.** Residual, z<sub>t+1</sub> = z<sub>t</sub> + f([z<sub>t</sub>, m, d]). f has 3 linear layers, 116 → 256 → 256 → 96, GELU between them. Here m is the 16-d material latent and d is 4 drop features: mass, height, and the landing node's rest x and y over the web radius.
- **Heads.** Position head: 3 linear layers, 96 → 256 → 256 → 351 (the 117 node positions). First-break head: 2 linear layers, 96 → 128 → 2.
- **Latent target.** A plain stop-gradient on the online encoder: the target is the same encoder applied to the true next frame, detached. There is no EMA copy and no momentum encoder.
- **Loss.** L = L<sub>latent</sub> + 1.0 · L<sub>ttf</sub> + 0.5 · L<sub>event</sub> + 1.0 · L<sub>pos</sub>, where:
  - L<sub>latent</sub> = MSE(predicted latents, stop-gradient encoded latents), divided by the target's mean per-dimension variance
  - L<sub>ttf</sub> = smooth L1 between the predicted and true countdown to first break, both divided by the countdown clip
  - L<sub>event</sub> = binary cross-entropy on the logit of "a thread breaks within 60 frames"
  - L<sub>pos</sub> = MSE on standardised node positions

  The head losses are applied to the encoded latents and to the predicted latents, and their gradients reach the encoder.
- **Optimizer.** AdamW, learning rate 1e-3 held constant (no schedule), weight decay 1e-4, gradient-norm clip 1.0, batch 128 windows.
- **Training length.** Three stages:
  1. Single-step warm-up, up to 3,000 iterations, stopping once the validation latent loss has fallen tenfold. It stopped at 200 to 600 iterations in every sequence and control run except experiment 1's control seed 2, which ran the full 3,000, as did the oracle.
  2. 6,000 iterations unrolling 5 steps.
  3. 4,000 iterations unrolling 10 steps.

  Each model took 9.2 to 15.4 min on CPU.
- **First-break head.** At every step it outputs a countdown to the first break, in model steps: clip · sigmoid(·), with the clip at 60 frames (6 steps at stride 10). It also outputs the event logit. The predicted first-break frame is the first open-loop step whose countdown is ≤ 0.5, times the stride. If no step gets there, it is the last step plus the remaining countdown. The AUC scores each rollout by its highest event probability over the open-loop rollout.
- **Stride.** 10 simulator frames per model step, which is 5 ms. The model encodes the contact frame only and rolls 11 steps open-loop, to 55 ms.
- **Parameters per arm.** 951,513 for the sequence and control arms of experiments 1 and 3. 948,985 for the oracle arm and for both experiment 2 arms.
- **Rollouts.** Every species gets 5 drops.

  | Experiment | Species | Rollouts (train / validation / held-out) | Rollouts that break |
  | --- | --- | --- | --- |
  | 1 | 120 | 600 (420 / 105 / 75) | 436 |
  | 2 | experiment 1's rollouts and split | | |
  | 3 | 224 | 1,120 (836 / 209 / 75) | 838 |

  The held-out set is the same in every experiment: 75 rollouts from 15 species, of which 61 break.

  The training species are every species not held out: 105 in experiment 1 and 209 in experiment 3. Each gives 4 of its 5 drops to training and 1 to validation, so validation is new drops on species the model trains on, not new species. Validation only ends the single-step warm-up and feeds the training checks reported here, and no checkpoint is chosen by it. The test set is the 15 held-out species.
- **Seeds.** 3 per sequence and control arm (0, 1, 2), and 1 for the oracle arm (0).

### Why the model steps 5 ms rather than 0.5 ms

An earlier stride comparison used the 12-silk setup of the first simulator runs: same model, seed 0, one model step per 1, 5 or 10 frames (`results/extensions/e5_stride.json`). First-break errors are over 64 breaking validation rollouts and 54 breaking held-out rollouts. Guessing the mean gives 7.51 ms and 7.76 ms.

| Model step | Validation latent loss / copy-previous-latent | Validation first-break MAE | Held-out first-break MAE | AUC, validation / held-out |
| --- | --- | --- | --- | --- |
| 0.5 ms | 0.904 | 12.91 ms | 18.48 ms | 0.608 / 0.734 |
| 2.5 ms | 0.668 | 5.56 ms | 11.00 ms | 0.957 / 0.801 |
| 5 ms | 0.873 | 3.69 ms | 7.30 ms | 0.978 / 0.810 |

- At 0.5 ms the transition barely beat copying the previous latent. Its first-break error was worse than guessing the mean, on validation and on held-out silks.
- 5 ms was the only stride that met all four criteria stated before the comparison:
  - latent loss below copy-previous-latent
  - validation timing at least 20% better than the mean
  - held-out timing better than the mean
  - open-loop position error at most 0.8 × both hold-first-frame and copy-previous-frame at frames 10, 20, 50 and 100
- By that comparison's own ranking rule (lowest latent-loss ratio), 2.5 ms came first.

### Latent-collapse check

- **Model checked.** The 12-silk, 2.5 ms-step model from the stride comparison (`results/extensions/e8_geometry.json`). The check was not repeated on the models of experiments 1–3.
- **What was measured.** The effective rank of the 96-d latent over 100 validation rollouts, frames 0 to 50. It was measured for the open-loop rollout and for the encoder applied to the true frames. The collapse rule, fixed beforehand: rank first falls below 50% of its contact-frame value.
- **What it showed:**
  - The contact frame is already low-rank: 3.9.
  - Open-loop rank rose to 32.4 at frame 30 (15 ms), fell to 2.4 by frame 40 (20 ms) and was 2.4 at frame 50.
  - The encoder on the true frames dropped at the same point, from 23.1 at frame 35 to 1.8 at frame 40. So the drop is in the data, not an open-loop failure.
  - By the stated rule there is no collapse.
- **Guard in training.** The latent loss is divided by the target's variance, so shrinking the latent cannot lower it. The head losses' gradients reach the encoder.
- **Models of experiments 1–3.** Final validation latent loss ranged from 0.576 to 1.459 times copy-previous-latent. Two runs ended above 1: experiment 1 control seed 2 (1.459) and experiment 3 sequence seed 0 (1.071).

## Three attempts

My first version trained on ten species. That was the mistake that shaped everything after it: the dynamics model had hundreds of rollouts to learn from, but the sequence-to-physics mapping had exactly ten examples: ten sequences, ten property sets. No encoder learns a mapping from ten pairs. It just assigns ten arbitrary codes and memorises them. Which is exactly what shuffling the sequences failed to disturb.

So the first real attempt, experiment 1, scaled to 105 training species. The sequence arm came out ahead of its control on node position, on every seed, by about 10%. Timing and strain overlapped. A first partial signal, and not much more.

If the embedding wasn't reaching the physics on its own, the obvious move was to ground it: map the sequence to the four law parameters first, then hand those to the world model. That attempt, experiment 2, failed at the first step and never got to the second. I fitted a ridge head from embedding to parameters on 985 rows from 174 species, cross-validated with species grouped, and it scored R² between −0.0286 and −0.0008 on all four. Cross-validation picked the strongest regularisation offered, which is a fit saying the best it can do is predict the mean. The grounded model then behaved exactly like its control, as it had to.

The third attempt, experiment 3, widened the input instead: every spidroin class sequenced for each species, 209 training species. This one beat its control on timing and position on every seed, though not on strain. The gap is widest from 5 to 20 ms, before anything breaks. I noticed that after the fact, not in the pre-stated rule, so it counts as post hoc. And it's the part I trust least: a model reading relatedness rather than chemistry would produce the same pattern, and a shuffled control can't tell those apart.

## Where the fault actually lies

At that point I still couldn't say whether the sequence lacked the information or the model was too weak to use it. On real protein data you usually can't tell. Here I could, because I built the simulator and knew the law by construction. So I ran the same architecture again with the four true law parameters handed to it instead of the sequence.

That version generalised to unseen species: 4.17 ms first-break error against 5.70 ms for guessing the mean, and AUC 0.949 on whether a thread breaks. Same architecture, same data, same split.

So the dynamics model was never the problem. The representation was, on the evidence of a single oracle seed against three for every other arm, which makes this the result most worth replicating.

## What actually happened

In none of the three experiments did every sequence-arm seed beat every shuffled-control seed on all three metrics, measured on the held-out species, so none met the rule. Across 3 experiments × 3 metrics, 3 of the 9 comparisons favoured the sequence on every seed, and none favoured the control. Each such complete separation happens roughly 1 time in 20 by chance, and the metrics within an experiment are correlated, so three of nine is suggestive, not established.

The direction is what keeps it interesting. Every complete separation went the sequence's way, and two of the three came from the experiment with the richest input. But the table also shows how far all of this sits from useful. Each sequence and control arm is worse than copying the true previous frame on trajectory-mean position and on strain. Each is also worse than guessing the mean break time on timing. Only the oracle beats the mean.

![Experiment 1 rollout error on unseen species: sequence model, shuffled control and simple baselines](results/exp1/rollout_error_curve.png)

The curve shows where the error comes from. Through the first 25 ms, the elastic part of the impact, both arms track the web closely, closer than copy-previous-frame does. From about 30 ms, as threads start to break, both degrade. That is where the material law matters most, and where a model that does not know the material has the least to go on.

Each cell is the sequence-arm range / shuffled-control range over three seeds, on the 75 held-out rollouts. First-break error is over the 61 that break. Position and strain are trajectory means from 5 to 55 ms. **Bold** marks a metric on which every sequence seed beat every control seed. The values are from `results/exp*/results.json`. The reference rows apply the same trajectory mean to the saved `reference` curves.

| | First-break MAE (ms) | Position RMSE / radius | Strain RMSE |
| --- | --- | --- | --- |
| Experiment 1: MaSp sequences, 105 species | 13.46–19.08 / 11.99–18.81 | **0.0422–0.0467 / 0.0476–0.0505** | 0.0625–0.0739 / 0.0630–0.0825 |
| Experiment 2: grounded through a ridge head | 13.93–17.68 / 13.63–17.28 | 0.0466–0.0470 / 0.0427–0.0468 | 0.0673–0.0832 / 0.0647–0.0761 |
| Experiment 3: full repertoire, 209 species | **12.11–13.88 / 14.69–18.46** | **0.0411–0.0447 / 0.0450–0.0468** | 0.0737–0.0874 / 0.0686–0.0742 |
| Oracle: true law parameters (experiment 1, one seed) | 4.17 | 0.0214 | 0.0450 |
| Guess the mean break time | 5.70 (experiments 1–2), 5.76 (experiment 3) | n/a | n/a |
| Hold the first frame | n/a | 0.0900 | 0.0213 |
| Copy the true previous frame | n/a | 0.0393 | 0.0124 |

Copy-the-true-previous-frame is handed the real previous frame at every step, so it is a much easier task than an open-loop rollout from contact.

## Why the result isn't better

Some of this is the setup being small, and some of it is a real limitation I'd want to fix before claiming anything. Worth separating the two.

**The setup is small:**

- one simulator
- one silk per web
- a four-parameter material law
- 15 held-out species, with 5 drops each
- three seeds per arm
- one representation probed: a frozen 8M ESM-2, mean-pooled, with no larger model, fine-tuning or per-residue features

**Real limitations:**

- **The material law gets toughness badly wrong for some silks.** It reproduces modulus, strength and strain at break exactly, but not toughness. In the first simulator check, over 12 silks, 7 needed their yield strain clipped. The worst toughness error was 147.9% (*Araneus pinguis*), and a second silk was at 110.5% (`data/silks.json`, `toughness_rel_error`). The species of experiments 1–3 go through the same conversion, recomputed from `results/exp*/species.json`:
  - Experiment 1, 120 species: 69 clipped, median error 1.4%, worst 69.1%.
  - Experiment 3, 224 species: 127 clipped, median error 1.6%, worst 1046.1%. The worst is *Yaginumaella striatipes*, a training species whose listed toughness is far below what its strength and strain at break imply.
  - All 15 held-out species are within 22.8%, so the test targets are not the badly converted ones.
- **Every sequence and control arm loses to copy-previous-frame on both position and strain.** Copy-previous-frame is a baseline that is handed the true previous frame. The oracle beats it on position but loses on strain.
- **Errors grow sharply once threads break,** which is exactly where the material law matters most.
- **The shuffled control does not rule out the model reading phylogeny rather than physics.** Which spidroin classes were sequenced, and how closely a species is related to the training species, both predict dragline mechanics.
- **The strongest experiment 3 signal is post hoc.** The gap is largest at 5 to 20 ms, before anything breaks. I noticed that after the fact, not in the pre-stated rule.
- **One experiment 3 run was restarted.** A data-routing bug wrote its newly simulated rollouts into experiment 1's folder. The results here come from the corrected rerun.

## What would settle it

The fault sits in the representation, so the next experiment is a representation that passes the probe before any world model is trained on it. The ridge probe needs no simulation and no world-model training, so it can act as a gate. A candidate that cannot predict the four law parameters on held-out species better than the mean is not worth simulating for. The ones I'd try first are those this sprint skipped: a larger ESM-2, per-residue features instead of a mean, and fine-tuning against the measured properties.

Passing the probe would not settle the phylogeny question, though. That needs a split that holds out whole genera or families, so that a model leaning on relatedness has no relatives in training to lean on. It also needs a control that keeps relatedness while breaking the sequence content, for example by swapping sequences only between close relatives. If a sequence model still beat that control on species with no relatives in training, that would be the result this sprint was after.

## The full run

[`results/experiment_log.md`](results/experiment_log.md) is a static copy of the log the three experiments wrote as they ran. It has the setup of each experiment, one line per trained model, each experiment's outcome against the rule, and the restart. It is unedited, so it still calls the three experiments "rungs", uses the project's earlier working name, and mentions two figure copies that are not in this repository. The field `rung1_id` in `results/exp3/species.json` is a leftover of the same name. Running the scripts writes a fresh log to `logs/sequence_experiments.md`, which is git-ignored.

## Running it

Python 3.14, CPU only. I ran it on a Windows laptop with 8 GB RAM.

```
python -m venv .venv
.venv\Scripts\activate                 # POSIX: source .venv/bin/activate
python -m pip install -U pip
python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
python -m pip install datasets==5.2.0   # only for the one-off data snapshot below
```

Take a local snapshot of the two Silkome tables. They are not redistributed here (see [Data](#data)). The command below writes them where the scripts look by default. To keep them elsewhere, pass `--masp-table` and `--full-table`.

```
python -c "import pathlib; from datasets import load_dataset; pathlib.Path('data/raw').mkdir(parents=True, exist_ok=True); load_dataset('lamm-mit/silkome-masp', split='full').to_pandas().to_csv('data/raw/silkome_masp.csv', index=False); load_dataset('lamm-mit/silkome-full-idv-grouped', split='full').to_pandas().to_parquet('data/raw/silkome_full_idv_grouped.parquet', index=False)"
```

Then run the three experiments in order. Experiments 2 and 3 reuse experiment 1's rollouts and split.

```
python exp_01_scale_species.py       # experiment 1: simulate 600 rollouts, train sequence/control/oracle arms (71 min)
python exp_02_property_prealign.py   # experiment 2: ridge head to law parameters, then both arms (70 min)
python exp_03_full_silkome.py        # experiment 3: full spidroin repertoire, 104 more species simulated (62 min)
```

- The times are the wall times of the original run on the laptop above. The first run also downloads the ESM-2 weights to the torch hub cache.
- Every input and output location is a flag, so you can point the scripts at your own folders. Run any script with `--help` to see them:

  | Flag | Default | What it holds |
  | --- | --- | --- |
  | `--masp-table` | `data/raw/silkome_masp.csv` | MaSp table snapshot |
  | `--full-table` | `data/raw/silkome_full_idv_grouped.parquet` | full table snapshot (experiment 3) |
  | `--data-dir` | `data/sim/` | simulated rollouts, one folder per experiment |
  | `--checkpoint-dir` | `checkpoints/` | trained models, one folder per experiment, plus caches |
  | `--results-dir` | `results/` | JSON results and figures in `results/exp1/`, `exp2/`, `exp3/` |
  | `--log-file` | `logs/sequence_experiments.md` | a plain-English log of each run |

- Rollouts, checkpoints and logs are git-ignored.
- After a completed run, `--write-only` redraws the figures from the saved results and checkpoints.

## Data

The silk properties and sequences come from the Spider Silkome database: Arakawa et al., "1000 spider silkomes: Linking sequences to silk physical properties", *Science Advances* 8(41), eabo6043 (2022), [doi:10.1126/sciadv.abo6043](https://doi.org/10.1126/sciadv.abo6043). They are used via two HuggingFace datasets from lamm-mit:

- the MaSp subset, [`lamm-mit/silkome-masp`](https://huggingface.co/datasets/lamm-mit/silkome-masp)
- the full table grouped by individual, [`lamm-mit/silkome-full-idv-grouped`](https://huggingface.co/datasets/lamm-mit/silkome-full-idv-grouped)

Both are licensed **[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)**. You may share and adapt them with attribution, **for non-commercial purposes only**.

The raw snapshots are not redistributed in this repository. Files here that are derived from them carry the same licence and attribution, non-commercial use only:

- `data/silks.json`
- `results/exp1/species.json`
- `results/exp3/species.json`

The two species files contain measured property values and sequences copied from the tables.

## Repository layout

| Path | Contents |
| --- | --- |
| `exp_01_scale_species.py`, `exp_02_property_prealign.py`, `exp_03_full_silkome.py` | the three experiments |
| `make_overview_figure.py` | the overview figure at the top of this page |
| `make_web_overview.py` | the simulator figure under The setup, drawn from one experiment 1 rollout |
| `run_experiment.py` | the shared training and metric code, and an earlier 10-species version of the experiment |
| `src/` | simulator, material law, world model, training and evaluation |
| `tests/` | checks on the simulator, the dataset and the trained model. They need locally generated data and skip what they cannot check |
| `data/` | web geometry, drop calibration and the 12 silks of the first simulator runs |
| `results/exp1/`, `results/exp2/`, `results/exp3/` | every number and figure quoted above |
| `results/experiment_log.md` | the log of the three experiments as they ran |
| `results/` (top level) | results of the earlier runs: the 12-silk world model (`metrics.json`, `results.md`, `extensions/`) and the 10-species sequence run (`sequence_experiment.json`, `findings.txt`) |
