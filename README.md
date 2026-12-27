<div align="center">

<img src="pinkscan/app/assets/logo.svg" width="88" alt="">

# PinkScan

Reads a breast ultrasound, and scores the lesion as benign or malignant.<br>
Then it shows which part of the image drove the score.

**[Open it in your browser](https://pinkscan.oumayma.workers.dev)**

<p>
<img src="https://img.shields.io/badge/Python-E0106F?logo=python&amp;logoColor=white" alt="Python">
<img src="https://img.shields.io/badge/JavaScript-E0106F?logo=javascript&amp;logoColor=white" alt="JavaScript">
<img src="https://img.shields.io/badge/TensorFlow-E0106F?logo=tensorflow&amp;logoColor=white" alt="TensorFlow">
<img src="https://img.shields.io/badge/Keras-E0106F?logo=keras&amp;logoColor=white" alt="Keras">
<img src="https://img.shields.io/badge/Streamlit-E0106F?logo=streamlit&amp;logoColor=white" alt="Streamlit">
<img src="https://img.shields.io/badge/ONNX_Runtime_Web-E0106F?logo=onnx&amp;logoColor=white" alt="ONNX Runtime Web">
<img src="https://img.shields.io/badge/Cloudflare-E0106F?logo=cloudflare&amp;logoColor=white" alt="Cloudflare">
</p>

</div>

<!-- WHY: two or three sentences from Oumayma go here. Why this project? -->

<a href="https://pinkscan.oumayma.workers.dev"><img src="docs/images/demo.webp" width="100%" alt="PinkScan in use: choosing a scan, running the model, comparing the heatmaps, moving the threshold and switching to dark mode"></a>

PinkScan gives each scan a score from 0 to 1, and shows what the score is based on. The model runs
inside your browser, so your image never leaves your device.

> [!IMPORTANT]
> PinkScan is not a medical device. Do not use it to make decisions about a patient.

## How does the model know?

<img src="docs/images/layers.webp" width="100%" alt="One scan on its way through the network: the scan, the first layer, halfway, the last layer, the areas that counted, and the score of 0.80, malignant">

These are the real signals of the network for one scan. It is a MobileNetV2, fine-tuned on 271
ultrasound images. The image gets smaller along the way, and
the last layer only has 49 squares left.
At 0.705 or above, the lesion is classified as malignant. This threshold was set on 58 other images,
before the final test.

[See the full method](docs/method.md).

## What the model looked at

<img src="docs/images/scans.webp" width="100%" alt="Six ultrasound scans, each turning into its heatmap: three benign above, three malignant below">

Six scans come with the app, and you can add your own. Pink marks what counted most for the answer.
The top row is benign and the bottom row is malignant. The model gets five right and misses the first
cancer, bottom left.

| | Left | Middle | Right |
|:--|:--|:--|:--|
| Benign | 0.017 | 0.261 | 0.289 |
| Malignant | 0.062, missed | 0.801 | 0.760 |

## Choosing the threshold

<img src="docs/images/wall.webp" width="100%" alt="The 57 test scans. As the threshold moves, the scans above it turn pink. At 0.705, 16 of 24 malignant scans are caught, with 7 false alarms among 33 benign ones">

These are all 57 scans of the final test. A scan turns pink when its score reaches the
threshold, which means the model calls it malignant. A lower threshold catches more cancers and raises more false alarms. You can move it yourself
in the app.

## How it works

```mermaid
flowchart LR
    A[Ultrasound image] --> B[Resize<br>224 by 224, gray]
    B --> C[MobileNetV2<br>fine-tuned]
    C --> D[Score<br>0 to 1]
    C --> E[Heatmap<br>what counted]
    D --> F[App]
    E --> F
```

The website has no server: ONNX Runtime Web runs the model inside your browser. On your own computer,
TensorFlow runs it instead. [More about the architecture](docs/architecture.md).

| Part | Made with |
|:--|:--|
| Languages | Python (3.11 to 3.13), JavaScript, HTML, CSS |
| Model | TensorFlow, Keras (MobileNetV2), NumPy, scikit-learn |
| App | Streamlit, Plotly, fpdf2 |
| Website | ONNX Runtime Web, hosted on Cloudflare |
| Tests | pytest, Ruff, GitHub Actions |
| Data | [Curated BUSI](https://doi.org/10.5281/zenodo.19047974), [BUS-BRA](https://doi.org/10.5281/zenodo.8231412) |

## Is it correct?

The model was tested once on 57 images it had never seen, then on 1,875 images from Brazil.

| Tested on | Malignant found | Benign cleared | ROC AUC |
|:--|:--|:--|:--|
| Final test | 16 of 24 | 26 of 33 | 0.80 |
| Brazil | 405 of 607 | 780 of 1,268 | 0.70 |

A ROC AUC of 0.5 is a coin toss and 1 is perfect. The model misses a third of the malignant lesions
in both tests, and raises more false alarms on the images from Brazil, which come from another
hospital and other scanners. That is too many errors for use with patients. See
[all results](docs/results.md).

## Run it yourself

With [uv](https://docs.astral.sh/uv/getting-started/installation/) installed:

```bash
git clone https://github.com/nasslahsen/pinkscan-breast-ultrasound.git
cd pinkscan-breast-ultrasound
uv run streamlit run app.py
```

<details>
<summary>With Docker or pip</summary>

Docker works on any system, including Intel Macs, which have no native TensorFlow 2.21 wheel:

```bash
docker compose up
```

With pip and Python 3.11 to 3.13:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install --no-deps -r requirements.txt
streamlit run app.py
```

</details>

To train the model again or run the tests, see [reproducing the results](docs/reproducing.md).

## Project structure

| Folder | Content |
|:--|:--|
| `pinkscan/` | The app, the model code and the training code |
| `web/` | The website version, in JavaScript |
| `models/` | The trained model and its test reports |
| `data/` | Six sample images and their sources |
| `scripts/` | Download, train, test and build |
| `tests/` | Automated tests |
| `docs/` | Method, results and architecture |

## Credits

Made by **Oumayma Nasslahsen**, biomedical engineering student at the
École Supérieure Mohammed VI d’Ingénieurs en Sciences de la Santé, Rabat. Supervised by **Mohamed Lazaar**.

The ultrasound images come from Curated BUSI (Aumente-Maestro et al.) and BUS-BRA (Gómez-Flores et
al.), both under CC BY 4.0. [Full references](docs/data.md#references).

The code is under the [MIT License](LICENSE).
