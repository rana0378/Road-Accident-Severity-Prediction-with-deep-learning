# Road Accident Severity Prediction with Deep Learning

This project predicts how severe a road accident will be (slight, serious or fatal) from things
like the road type, weather, light conditions, time of day and the vehicle involved. I built it in
PyTorch and compared it against two simpler models to see whether a neural network actually helps.

One thing to know up front: the dataset in this repo is **synthetic**. I generate it with a script
so the whole project runs without downloading anything. That means the scores below show the
pipeline works, not how well this would do on real crash data. There's a section at the end on
swapping in a real dataset.

## What it does

You give it details about an accident, and it returns a probability for each severity class:

```
accident details -> preprocessing -> neural network -> Slight / Serious / Fatal
```

The inputs are:

- **Road:** road type, junction, surface, urban or rural, pedestrian crossing nearby, speed limit
- **Conditions:** weather, light condition
- **Time:** hour, month, day of week
- **Vehicle and driver:** vehicle type, vehicle age, number of vehicles, driver age, driver gender

## Running it

You need Python 3.9 or newer.

```bash
git clone https://github.com/YOUR_USERNAME/road-accident-severity.git
cd road-accident-severity

python -m venv venv
source venv/bin/activate        # on Windows: venv\Scripts\activate
pip install -r requirements.txt

./run_all.sh
```

`run_all.sh` generates the data, trains the model, evaluates it and runs a sample prediction.
It takes a minute or two on a normal laptop. If you're on Windows without Git Bash or WSL, run
these one at a time instead:

```bash
python -m src.data_generator --n 60000
python -m src.train
python -m src.evaluate
python -m src.predict
```

To try your own case, pass the fields as JSON:

```bash
python -m src.predict --json '{"road_type": "Single carriageway", "weather": "Raining",
  "light_condition": "Darkness - no lights", "road_surface": "Wet or damp", "junction": "None",
  "area_type": "Rural", "day_of_week": "Sat", "vehicle_type": "Motorcycle",
  "driver_gender": "Male", "pedestrian_crossing": "None within 50m", "speed_limit": 60,
  "num_vehicles": 2, "driver_age": 24, "vehicle_age": 6, "hour": 2, "month": 11}'
```

That example (a motorcycle on a dark, wet, rural road at 2am) comes back as Fatal with about 55%
probability, and a 20 mph daytime roundabout comes back as Slight with about 94%. Not a proper
test, but a useful gut check that the model learned sensible patterns.

## How it works

**Data.** About 80% of accidents are slight, 17% serious and only 3% fatal, so the classes are
very unbalanced. I split the data 70/15/15 into train, validation and test sets, keeping the same
class mix in each.

**Features.** Categories like weather and vehicle type are turned into learned embeddings rather
than one-hot columns. Hour and month are encoded as sine and cosine so that 23:00 and 00:00 end up
close together, and there's a simple "is night" flag.

**Model.** A small network (three hidden layers of 256, 128 and 64 units, with batch norm and
dropout), around 54,000 parameters. It trains in about 15 seconds on a CPU.

**Dealing with the imbalance.** Accuracy is misleading here, since predicting "slight" every time
already scores 80%. So I did three things: used a focal loss with class weights, picked the best
epoch by macro-F1 instead of loss, and tuned a per-class probability scale on the validation set
(never the test set).

## Results

Scores on 9,000 held-out test rows:

| Model | Accuracy | Macro-F1 | AUC | Serious recall | Fatal recall |
|---|---|---|---|---|---|
| Neural network | 0.789 | 0.548 | 0.842 | 0.488 | 0.289 |
| Logistic regression | 0.670 | 0.476 | 0.821 | 0.431 | 0.696 |
| Gradient boosting | 0.683 | 0.498 | 0.827 | 0.514 | 0.582 |

The neural network wins on accuracy, macro-F1 and AUC. The catch is fatal recall. The two baselines
find more fatal cases, but only because they predict "fatal" far too often, so most of those
predictions are wrong. The neural network is more conservative.

![Confusion matrix](outputs/confusion_matrix.png)

The most important features (measured by shuffling each one and seeing how much the score drops)
were speed limit, urban vs rural, vehicle type, hour of day and lighting.

![Feature importance](outputs/feature_importance.png)

The other plots (ROC curves, training curves, model comparison) are in the `outputs` folder.

## Limitations

- **The data isn't real.** Severity is generated from a formula plus random noise, so I built the
  patterns the model finds. Real crashes depend on things this dataset doesn't have, like impact
  speed, seatbelt use and how quickly help arrives.
- **Fatal accidents are still hard to catch.** Recall is 0.29, and most missed fatal cases get
  labelled serious instead. If missing a fatal case is much worse than a false alarm, increase the
  fatal value in `class_scales` (see `tune_class_scales` in `src/utils.py`).
- **No location or traffic data.** Those would probably help a lot on a real dataset.
- **It's a learning project.** Please don't use it for real safety decisions.

## Using real data

Real datasets worth trying are the UK STATS19 data on data.gov.uk, the UK Road Safety datasets on
Kaggle, or the US Accidents dataset. You'll need to build a CSV with the columns listed above plus
a `severity` column (0 = slight, 1 = serious, 2 = fatal). STATS19 codes fatal as 1 and slight as 3,
so those need flipping. Then:

```bash
python -m src.train --data your_file.csv
python -m src.evaluate
```

The column lists are in `src/config.py`. I've only tested the synthetic data path, so expect to do
some work mapping real columns to this format.

## Ideas for next steps

- Add an exploratory data analysis notebook once I'm on real data
- Try location features and joining in weather data
- Try a TabTransformer and compare it to this network
- Calibrate the probabilities and add SHAP explanations
- Wrap the predictor in a small Streamlit app

## Project layout

```
run_all.sh
requirements.txt
data/         generated CSV and train/test splits
models/       saved network and preprocessor
outputs/      plots and metrics
src/
  config.py         feature lists and hyperparameters
  data_generator.py synthetic data
  preprocess.py     cleaning, encoding, splitting
  model.py          the network and focal loss
  train.py          training loop
  evaluate.py       metrics, baselines, plots
  predict.py        predict a single accident
  utils.py          helpers
```

## Author

Rana Nandy
