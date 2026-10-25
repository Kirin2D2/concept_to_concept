"""Model implementations: the v1 defaults and DiffusersGenerator. Each needs its optional extra:

    SDXLLightningGenerator  pip install concept_to_concept[diffusers]
    DiffusersGenerator      pip install concept_to_concept[diffusers]
    Florence2Detector       pip install concept_to_concept[florence]
    WordNetExtractor        pip install concept_to_concept[wordnet]

Import them from their modules (e.g. concept_to_concept.models.florence2) so that heavy
dependencies load only when used.
"""
