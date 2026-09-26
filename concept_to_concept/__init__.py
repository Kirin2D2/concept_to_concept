import importlib.metadata
import pathlib
from copy import deepcopy

import anywidget
import traitlets
from tqdm import tqdm
from . import casestudy_utils as csu
from . import clean_utils as cu
from . import utils as concept_utils

import pandas as pd
import numpy as np

import torch

try:
    __version__ = importlib.metadata.version("widget")
except importlib.metadata.PackageNotFoundError:
    __version__ = "unknown"

WHICH_COL = "concept"


class Widget(anywidget.AnyWidget):
    _esm = pathlib.Path(__file__).parent / "static" / "Widget.js"
    _css = pathlib.Path(__file__).parent / "static" / "Widget.css"

    anchor_concept = traitlets.Unicode("person").tag(sync=True)
    which_score = traitlets.Unicode("persistence").tag(sync=True)
    associated_concepts_data = traitlets.Dict().tag(sync=True)
    concept_persistence_data = traitlets.List().tag(sync=True)
    axes_of_variation = traitlets.List().tag(sync=True)
    axis_of_variation = traitlets.Unicode("").tag(sync=True)

    avgconf_thresh = traitlets.Float(0.01).tag(sync=True)
    max_value = traitlets.Int(100).tag(sync=True)

    distances = traitlets.List().tag(sync=True)
    label_to_index = traitlets.Dict().tag(sync=True)
    filter_threshold = traitlets.Float(0.55).tag(sync=True)
    filtered_pairs = traitlets.List().tag(sync=True)
    co_occurrence_pairs = traitlets.List().tag(sync=True)

    images_one = traitlets.List().tag(sync=True)
    concept_one = traitlets.Unicode("elderly").tag(sync=True)
    prompts_one = traitlets.Dict().tag(sync=True)
    images_two = traitlets.List().tag(sync=True)
    concept_two = traitlets.Unicode("young").tag(sync=True)
    prompts_two = traitlets.Dict().tag(sync=True)
    # exclude_term = traitlets.Unicode("neeeeeman").tag(sync=True)

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # print("args", kwargs)

        main_folder_path = kwargs["data_path"]
        if "folders" in kwargs:
            folders = kwargs["folders"]
        else:
            folders = None
        which_label_extraction = "dense_bbox_labels"
        threshold = 1

        self.all_data = concept_utils.aggregate_csvs(
            main_folder_path, which_label_extraction, threshold, listFolders=folders
        )
        #
     
        # self.all_data = kwargs["df"]
        
        self.concept_prompts = concept_utils.get_concept_prompt(self.all_data)
        self.search_over = self.get_co_occurrence()


        # A1 Initialize associated_concepts_data with the initial concept
        axes_of_variation = self.all_data["value"].value_counts().index.tolist()

        axes_of_variation.insert(0, "")
        # print(axes_of_variation)
        self.axes_of_variation = axes_of_variation
        self.calculate_associated_concepts({"new": self.anchor_concept})

        # A2 Initialize persistance_aggregation
        self.aggregate_persistance({"new": self.which_score})

        # A3 Co-Occurences
        filtered_df = concept_utils.get_middle_quantile_concepts(
            self.all_data, 0.01, 0.25, WHICH_COL
        )
        co_occurrence_matrix = concept_utils.get_cooc_mat(filtered_df, which_col=WHICH_COL)
        high_pairs = concept_utils.get_high_cooc(co_occurrence_matrix, co_occurrence_matrix, 5)
        association_rules = concept_utils.get_high_3(high_pairs, 1000)
        search_over = pd.concat(list(association_rules.values())).drop_duplicates()
        # print("search_over", search_over.to_dict(orient="records"))
        self.co_occurrence_pairs = search_over.to_dict(orient="records")

    #     # A4 Surprise score
        self.calculate_surprise()
        self.calculate_filtered_pairs({"new": self.filter_threshold})

        # A5 Visual analysis
        self.get_images_one({"new": self.images_one})
        self.get_images_two({"new": self.images_two})

    #     # Set up observers
        self.observe(self.calculate_associated_concepts, names="anchor_concept")
        self.observe(self.calculate_associated_concepts, names="axis_of_variation")
        self.observe(self.aggregate_persistance, names="which_score")
        self.observe(self.aggregate_persistance, names="avgconf_thresh")
        self.observe(self.calculate_filtered_pairs, names="filter_threshold")
        self.observe(self.get_images_one, names="concept_one")
        self.observe(self.get_images_two, names="concept_two")
        # self.observe(self.get_images, names="exclude_term")

    #     return

    def calculate_associated_concepts(self, change):
        new_concept = self.anchor_concept
        df_copy = deepcopy(self.all_data)
        value_counts = df_copy["prompt"].value_counts()
        filtered_value_counts = value_counts[
            value_counts.index.str.contains(new_concept)
        ]
        images_per_prompt = filtered_value_counts.sum()
        df_copy = df_copy.drop_duplicates(subset=["prompt", "global_idx"])


        probability_dist = concept_utils.concept_probability_distribution(
            (self.axis_of_variation + " " + new_concept).strip(),
            self.all_data,
            total_counts=images_per_prompt,
            which_col=WHICH_COL,
            verbose=True,
        )
        self.associated_concepts_data = probability_dist.to_dict()

        return

    def aggregate_persistance(self, change):

        df_copy = deepcopy(self.all_data)
        value_counts = df_copy["prompt"].value_counts()
        counterfactual_prompts = list(value_counts.index)
        num_unique_prompts = len(counterfactual_prompts)
        counterfactual_prompts = counterfactual_prompts
        counterfactual_preds = []
        dfg_prompt = df_copy.groupby("prompt")
        grouped = dfg_prompt[WHICH_COL].value_counts()

        for prompt in tqdm(counterfactual_prompts):
            images_per_prompt = value_counts[prompt]

            probs = concept_utils.get_concept_probabilities1(
                grouped, images_per_prompt, prompt, which_col=WHICH_COL
            )
            # print('probs',probs)
            counterfactual_preds.append(probs)
        agg_results = concept_utils.get_agg_results(counterfactual_preds, num_unique_prompts)
        vals_sorted, _ = concept_utils.calculate_persistance(
            agg_results,
            which_score=self.which_score,
            metric="CoV",
            k=10,
            avgconf_thresh=self.avgconf_thresh,
        )
        # make vals_sorted a list of dicts
        vals_sorted = [{index: value} for index, value in vals_sorted.items()]

        # print("AR", vals_sorted)
        self.concept_persistence_data = vals_sorted

        return

    def get_co_occurrence(self):

        df_copy = deepcopy(self.all_data)

        filtered_df = concept_utils.get_middle_quantile_concepts(df_copy, 0.01, 0.25, WHICH_COL)
        co_occurrence_matrix = concept_utils.get_cooc_mat(filtered_df, which_col=WHICH_COL)
        high_pairs = concept_utils.get_high_cooc(co_occurrence_matrix, co_occurrence_matrix, 5)

        association_rules = concept_utils.get_high_3(high_pairs, 1000)
        search_over = pd.concat(list(association_rules.values())).drop_duplicates()
        # print('search_over',search_over.columns)
        return search_over

    def calculate_surprise(self):

        search_over = self.search_over
        if torch.cuda.is_available():
            device = torch.device("cuda")
        else:
            device = torch.device("cpu")

        unique_labels = list(
            set(
                list(search_over["label1"].unique())
                + list(search_over["label2"].unique())
            )
        )
        label_to_index = {label: idx for idx, label in enumerate(unique_labels)}
        distances = cu.get_clip_distances(unique_labels, device)

        # print("distances", len(distances.tolist()))

        self.distances = distances.tolist()
        self.label_to_index = label_to_index

        return

    def calculate_filtered_pairs(self, change):

        a = self.search_over
        THRESHOLD = self.filter_threshold
        label_to_index = self.label_to_index
        distances = np.asarray(self.distances, dtype=np.float32)
        
        # Filter rows to only include labels that exist in label_to_index and are within distance matrix bounds
        valid_rows = a[
            a['label1'].isin(label_to_index.keys()) & 
            a['label2'].isin(label_to_index.keys())
        ]
        
        # Apply filter_pairs only on valid rows
        filtered_pairs = valid_rows[
            valid_rows.apply(
                concept_utils.filter_pairs, axis=1, args=(label_to_index, distances, THRESHOLD)
            )
        ]

        self.filtered_pairs = filtered_pairs.to_dict(orient="records")

        return
        

    def get_images_one(self, change):
        print(self.concept_prompts)

        df_copy = deepcopy(self.all_data)

        def processFilename(filename):
            return filename.replace("./", "../")

        df_copy["filename"] = df_copy["filename"].map(lambda x: processFilename(x))

        filtered_results = cu.filter_df_by_label(df_copy, self.concept_one, "neeeeeman")

        which_label_extraction = "dense_bbox_labels"
        croppedImages = cu.crop_images(
            filtered_results, self.concept_one, which_label_extraction
        )

        self.images_one = croppedImages
        self.prompts_one = self.concept_prompts[self.concept_one]
        

    def get_images_two(self, change):

        df_copy = deepcopy(self.all_data)

        def processFilename(filename):
            return filename.replace("./", "../")

        df_copy["filename"] = df_copy["filename"].map(lambda x: processFilename(x))

        filtered_results = cu.filter_df_by_label(df_copy, self.concept_two, "neeeeeman")

        which_label_extraction = "dense_bbox_labels"
        croppedImages = cu.crop_images(
            filtered_results, self.concept_two, which_label_extraction
        )

        self.images_two = croppedImages
        self.prompts_two = self.concept_prompts[self.concept_two]
        
        return

