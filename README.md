<div align="center">

# 🩷 vessel-enhancement

**Hessian-based vesselness filters (Frangi · Sato · Meijering) on synthetic angiography phantoms, in 2D and 3D**

![Python](https://img.shields.io/badge/Python-3.9+-ff69b4?style=flat-square&logo=python&logoColor=white)
![scikit-image](https://img.shields.io/badge/scikit--image-0.2x-c471ed?style=flat-square)
![tests](https://img.shields.io/badge/tests-7%20passing-f7a1c4?style=flat-square)
![license](https://img.shields.io/badge/license-MIT-b388eb?style=flat-square)

<img src="figures/comparison_2d.png" width="100%"/>

</div>

## 🌸 Why

Before training a deep network on CTA vessels, it helps to know what classic
**multiscale Hessian filters** can already do. This mini-project builds
synthetic phantoms with an **exact ground truth** (a branching 2D vessel tree
and 3D tubes of different radii) and compares three filters with
threshold-free metrics.

## 📊 Results

Produced by `python examples/demo.py` (seed 8, σ ∈ {1, 2, 3, 4} in 2D, {1, 2, 3} in 3D):

| Filter | 2D AUC | 2D best Dice | 3D AUC | 3D best Dice |
|---|---|---|---|---|
| Frangi | 0.970 | 0.745 | 0.979 | 0.799 |
| Sato | 0.999 | 0.933 | 1.000 | 0.927 |
| Meijering | 0.999 | 0.937 | 0.999 | 0.891 |

*Best Dice* is the Dice score at the best global threshold, so it is an upper
bound for a simple thresholding pipeline. Frangi's vesselness drops at
bifurcations and on thick vessels, which explains its lower Dice here.

<div align="center"><img src="figures/mip_3d.png" width="80%"/></div>

## 💻 Usage

```bash
pip install -r requirements.txt
python examples/demo.py      # figures + results table
pytest -q                    # 7 tests
```

```python
from vesselkit import vessel_tree_2d, enhance, roc_auc

img, gt = vessel_tree_2d(seed=8)
response = enhance(img, method="sato", sigmas=(1, 2, 3, 4))
print(roc_auc(response, gt))
```

`enhance` works on 2D images and 3D volumes (e.g. a CTA loaded with nibabel).

## 🗂️ Structure

```
vesselkit/   phantom.py · filters.py · evaluate.py
examples/    demo.py
tests/       test_vesselkit.py
figures/     generated figures
```

## 🔭 Next steps

- Run the filters on real CTA (TopBrain / TopCoW) and use the response as an extra input channel for a 3D U-Net
- Add Jerman's vesselness and an optimally oriented flux (OOF) filter

---
<div align="center"><sub>Made with 💕 by <a href="https://github.com/ChelabiMaroua">Maroua Cerine Chelabi</a></sub></div>
