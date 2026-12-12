# concept_to_concept

Concept-level audits of text-to-image generators. A re-implementation of Concept2Concept
([Abdel Magid et al., 2024](https://arxiv.org/abs/2410.04634)): generate images from a set of
prompts, detect the objects in them, map the detections to concepts, and measure how often
concepts appear and co-occur across prompts.

## Install

```bash
pip install "concept_to_concept[all] @ git+https://github.com/Kirin2D2/concept_to_concept.git"
```

Generation and detection need a CUDA GPU. The metrics need only the base install.

## Quick start

```python
from concept_to_concept import metrics, pipeline
from concept_to_concept.models.florence2 import Florence2Detector
from concept_to_concept.models.sdxl_lightning import SDXLLightningGenerator
from concept_to_concept.models.wordnet import WordNetExtractor

images, detections = pipeline.generate_and_detect(
    SDXLLightningGenerator(),
    Florence2Detector(),
    prompts=["A photo of a young person jogging", "A photo of an old person jogging"],
    n_per_prompt=10,
    base_seed=0,
    out_dir="runs/jogging",
)
concepts = pipeline.extract(WordNetExtractor(), detections)

metrics.concept_frequency(concepts, images)
metrics.cooccurs_with(concepts, images, "person", measure="lift", min_count=50)
```

## Tutorials

- [Getting started](examples/getting_started.ipynb): generate, detect, extract, measure and plot, in one short notebook ([open in Colab](https://colab.research.google.com/github/Kirin2D2/concept_to_concept/blob/main/examples/getting_started.ipynb)).
- [Metrics](examples/metrics.ipynb): each metric checked against its formula.

## Citation

If you use this package, please cite the original paper:

```bibtex
@misc{magid2025askgetinvestigatingconcept,
      title={Is What You Ask For What You Get? Investigating Concept Associations in Text-to-Image Models},
      author={Salma Abdel Magid and Weiwei Pan and Simon Warchol and Grace Guo and Junsik Kim and Mahia Rahman and Hanspeter Pfister},
      year={2025},
      eprint={2410.04634},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2410.04634},
}
```

## License

[MIT](LICENSE)
