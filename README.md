# PhiSpy

Do people like buildings with more golden rectangles? PhiSpy looks for the golden ratio (φ ≈ 1.618) and the Fibonacci
sequence in art, architecture and nature, and tests what it finds.

**Start with [`notebooks/phispy_paper.ipynb`](notebooks/phispy_paper.ipynb).** If GitHub can't show it, download it or open it with
[nbviewer](https://nbviewer.org/github/dora-mitic/PhiSpy/blob/main/notebooks/phispy_paper.ipynb).

## What came out

- **Buildings:** the hypothesis is not supported. Better liked buildings don't have more golden rectangles (33 buildings, p = 0.59).
- **Bodies in art:** the parts of an arm follow 3, 5, 8, 13 closely. The hand is typically 3.0.
- **Nature:** plants do count in Fibonacci numbers. The nautilus shell is not a golden spiral: it grows 1.31 times every quarter turn, not 1.618.

## How it works

1. Photos of buildings are straightened, and edges that belong to texture are ignored.
2. The program finds shapes such as windows, doors and rows, and checks which are golden, within 5%.
3. If a real edge cuts a golden rectangle into a square and a smaller golden rectangle, the sequence goes on and earns more points.
4. Every other ratio from 1.1 to 2.6 is counted by the same rules, so φ has something to beat.

The test plan, [`hypothesis.md`](notebooks/hypothesis.md), was written before the test buildings were measured.

## Files

| | |
|---|---|
| `notebooks/phispy_paper.ipynb` | the study |
| `notebooks/phispy.ipynb` | the first version, with corner points |
| `notebooks/phispy_eye.py` | finds golden rectangles on a building |
| `notebooks/phispy_buildings.py` | straightens photos of buildings |
| `notebooks/phispy_parts.py` | faces, bodies and windows |
| `notebooks/phispy_nature.py` | spirals in plants, shells, storms and galaxies |
| `notebooks/phispy_study.py`, `phispy_test.py` | measures all buildings, then runs the three tests |
| `notebooks/benchmark.py` | compares the first version with this one |
| `trainer/` | a page for drawing the golden rectangles you see yourself |

## Run it

```bash
python -m venv venv
venv\Scripts\activate            # Windows
source venv/bin/activate         # macOS and Linux
pip install -r requirements.txt
python notebooks/get_models.py   # downloads the MediaPipe models
jupyter notebook notebooks/phispy_paper.ipynb
```

The photos are not in the repository. Authors, licences and links are in
[`notebooks/credits.json`](notebooks/credits.json). The trainer starts with `python trainer/trainer.py`, runs only on your
computer, and shows the photos in your `images` folder.
