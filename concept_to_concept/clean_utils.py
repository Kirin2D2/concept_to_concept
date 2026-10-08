from nltk.corpus import wordnet as wn
from tqdm import tqdm
import pandas as pd
import webcolors
from nltk.stem import WordNetLemmatizer
import re
import nltk
import warnings

import cv2
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from PIL import Image
import math
import random
import ast
from collections import Counter
from itertools import combinations

import torch
import inflect
import seaborn as sns

from transformers import CLIPTextModel, CLIPTokenizer
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from scipy.spatial.distance import cosine

# Suppress specific warnings from NLTK/WordNet
warnings.filterwarnings("ignore", message="Discarded redundant search for Synset*")


_nlp = None


def nlp(text):
    """Run spaCy's English model, loading it on first use (the Widget never needs it)."""
    global _nlp
    if _nlp is None:
        try:
            import spacy
            _nlp = spacy.load("en_core_web_sm")
        except (ImportError, OSError) as e:
            raise ImportError(
                "This function needs spaCy and its English model: "
                "pip install spacy && python -m spacy download en_core_web_sm"
            ) from e
    return _nlp(text)


# Initialize the WordNet lemmatizer
lemmatizer = WordNetLemmatizer()


def parse_list_from_string(s):
    s = s.strip("[]")
    items = s.split(",")
    items = [item.strip(" \" '") for item in items]
    return items


def split_and_flatten(lst):
    return list(set([word for element in lst for word in element.split()]))


def is_tangible(word):
    tangible_hypernyms = [
        "object.n.01",
        "physical_entity.n.01",
        "artifact.n.01",
        "Synset('object.n.01')",
        "Synset('physical_entity.n.01')",
        "Synset('entity.n.01')",
    ]  # Examples of tangible categories
    for synset in wn.synsets(word):
        # Check all hypernyms for any tangible indicators
        for hyper in synset.closure(lambda s: s.hypernyms()):

            if hyper.lexname() in [
                "noun.object",
                "noun.substance",
                "noun.artifact",
                "noun.person",
                "noun.animal",
                "noun.body",
                "noun.Tops",
            ]:
                return True
            if str(hyper) in tangible_hypernyms:
                return True

    return False


def filter_nouns(keywords):
    only_nouns = set()
    for keyword in tqdm(keywords):

        try:
            # doc = nlp(keyword)
            # if doc[0].pos_ == 'NOUN' and is_tangible(keyword):
            #    only_nouns.add(keyword)
            if is_tangible(keyword):
                only_nouns.add(keyword)
        except:
            print("passing on ", keyword)
    return only_nouns


def clean_keywords(phrase, only_nouns):
    clean_list = []

    # Use regex to remove non-alphanumeric characters and hyphens, then split into words
    words = re.sub(r"[^\w\s]|-", " ", phrase).split()

    # Lemmatize words and filter based on the criteria
    lemmatized = [
        lemmatizer.lemmatize(word.lower())
        for word in words
        if word.lower() not in ("and", "of", "or", "a")
        and not is_web_color(word)
        and word in only_nouns
    ]

    clean_list.extend(lemmatized)
    return list(set(clean_list))


def is_web_color(string):
    try:
        webcolors.name_to_rgb(string.lower())
        return True
    except ValueError:
        return False


def split_to_list(caption, only_nouns):
    caption = caption.replace("The image shows", "").replace(".", "").replace("-", " ")
    words = caption.split()
    cleaned = []
    for word in words:

        word = word.lower()
        word = lemmatizer.lemmatize(word.lower())
        c1 = word not in ("and", "of", "or", "a", "there", "in")
        c2 = not is_web_color(word)
        c3 = word in only_nouns
        if c1 and c2 and c3:
            cleaned.append(word)

    return list(set(cleaned))


def filter_by_freq(df, min_frequency):
    label_frequency = df["concept"].value_counts()
    frequent_labels = label_frequency[label_frequency >= min_frequency].index.tolist()

    def filter_df_by_frequent_labels(df, frequent_labels):
        # Filter the DataFrame to keep only rows where 'concept' is in 'frequent_labels'
        return df[df["concept"].isin(frequent_labels)]

    filtered_df = filter_df_by_frequent_labels(df, frequent_labels)
    # print(f"Original number of unique labels: {len(label_frequency)}")
    # print(f"Number of frequent labels retained: {len(frequent_labels)}")
    return filtered_df


# Function to check if a word is a noun
def is_noun(word):
    doc = nlp(word)
    return any(token.pos_ == "NOUN" for token in doc)


# Function to check if a word is a noun, proper noun, or relevant adjective
def is_relevant(word):
    doc = nlp(word)
    for token in doc:
        if token.pos_ in {"NOUN", "PROPN"} or (token.pos_ == "ADJ" and token.ent_type_):
            return True
    return False


# Function to check if a word has a noun sense
def has_noun_sense(word):
    # Get all synsets of the word
    synsets = wn.synsets(word)
    # Check if any synset is a noun
    return any(
        synset.pos() == "n"
        for synset in synsets or word.endswith("less") or word == "naked"
    )


def get_all_nouns(df_column):
    omit_list = ["it", "at", "are", "out", "be", "an", "as", "s", "no"]

    # Extracting all words
    all_words = " ".join(df_column).lower()
    all_words = re.findall(r"\b\w+\b", all_words)
    only_nouns = filter_nouns(set(all_words))
    only_nouns = {
        element
        for element in only_nouns
        if len(element) > 1 and element not in omit_list
    }
    # Filtering the set to keep only nouns
    only_nouns = {word for word in only_nouns if has_noun_sense(word)}

    return only_nouns


# Create an engine instance
p = inflect.engine()


def contextual_nouns(text):
    # Process the text with spaCy
    doc = nlp(text)

    # List to store contextually relevant nouns
    context_nouns = []

    # Analyze tokens
    for token in doc:
        # Check for nouns based on syntactic dependencies

        if token.text.endswith("less") or token.text == "naked":
            ## important to keep for words like shirtless
            context_nouns.append(token.text)
        else:
            if token.pos_ == "NOUN" and token.dep_ in ["nsubj", "dobj", "pobj", "attr"]:
                singular_return = p.singular_noun(token.text)
                if singular_return:
                    context_nouns.append(singular_return)
                else:
                    context_nouns.append(token.text)
            # Optionally, add nouns from compound phrases
            # if token.dep_ == 'compound':
            #    head = token.head.text if token.head.pos_ == 'NOUN' else ''
            #    context_nouns.append(f"{token.text} {head}".strip())

    # print("Contextually relevant nouns:", context_nouns)
    return context_nouns


def cluster_labels(df, num_clusters):

    # Assuming df is your DataFrame and 'nouns_from_caption' is the column with lists
    # Flatten the list of lists
    flattened_list = [item for item in df["concept"]]

    # Use Counter to get counts
    item_counts = Counter(flattened_list)

    from transformers import CLIPProcessor, CLIPModel
    from sklearn.cluster import KMeans
    import numpy as np

    # Initialize CLIP
    model_name = "openai/clip-vit-base-patch32"
    model = CLIPModel.from_pretrained(model_name)
    processor = CLIPProcessor.from_pretrained(model_name)

    terms = [f"A photo of a {t}" for t in list(item_counts.keys())]
    # print(f"Number of terms - - {len(terms)}")
    # Encode terms using CLIP
    text_inputs = processor(
        text=terms, return_tensors="pt", padding=True, truncation=True
    )
    with torch.no_grad():
        text_features = model.get_text_features(**text_inputs).numpy()

    # Apply clustering
    kmeans = KMeans(n_clusters=num_clusters, random_state=0).fit(
        text_features
    )  # Adjust clusters based on your data
    labels = kmeans.labels_
    terms = [t for t in list(item_counts.keys())]
    # Analyze clusters
    clustered_terms = {}
    for term, label in zip(terms, labels):
        if label not in clustered_terms:
            clustered_terms[label] = []
        clustered_terms[label].append(term)

    # Invert the dictionary
    concept_to_cluster = {
        concept: cluster
        for cluster, concepts in clustered_terms.items()
        for concept in concepts
    }

    df["cluster_number"] = df["concept"].apply(lambda x: concept_to_cluster[x])
    df["cluster_labels"] = df["cluster_number"].apply(lambda x: clustered_terms[x])
    df["str_cluster_labels"] = df["cluster_number"].apply(
        lambda x: str(clustered_terms[x])
    )
    return df


################################################################################################################
###############START THE PROBABILITY RELATED STUFF ################################
################################################################################################################


def concept_probability_distribution(
    anchor, df, total_counts, which_col="concept", verbose=False
):
    # print("anchor", anchor, df.shape, total_counts, which_col)
    df_filtered = df[df["prompt"].str.contains(anchor)]

    # Count the frequency of each concept
    concept_counts = (
        df_filtered[which_col].value_counts().nlargest(50)
    )  # Adjust k here if needed, currently set to 10

    # Calculate the probability distribution
    # total_counts = 100#concept_counts.sum()
    concept_probabilities = concept_counts / total_counts
    # print(concept_probabilities)
    return concept_probabilities


def visualize_predictions(anchor, df, total_counts, which_col="concept", verbose=False):

    concept_probabilities = concept_probability_distribution(
        anchor, df, total_counts, which_col
    )
    if verbose:
        # print(concept_probabilities)
        pass
    # Plotting
    plt.figure(figsize=(10, 6))
    sns.barplot(
        x=concept_probabilities.values, y=concept_probabilities.index, palette="viridis"
    )
    plt.title(f"Probability Distribution of Top Concepts for: {anchor}")
    plt.xlabel("Probability")
    plt.ylabel("Concept")
    plt.show()


import numpy as np

# Set pandas option to display all rows
# pd.set_option('display.max_rows', None)


def softplus(x):
    return np.log1p(np.exp(x))


def get_concept_probabilities(sentence, df, total_counts, which_col="concept"):
    df_filtered = df[df["prompt"].str.contains(sentence)]

    # Count the frequency of each concept
    concept_counts = df_filtered[
        which_col
    ].value_counts()  # .nlargest(50)  # Adjust k here if needed, currently set to 10

    # Calculate the probability distribution
    # total_counts = concept_counts.sum()
    concept_probabilities = concept_counts / total_counts
    return list(concept_probabilities.items())


def get_agg_results(counterfactual_preds, num_unique_prompts, which_col="concept"):
    ## We have to do this initialization because those with 0 confidence
    ## are very important for variance calculation.
    set_of_all_labels = list(
        set(
            [
                label
                for prediction_list in counterfactual_preds
                for label, confidence in prediction_list
            ]
        )
    )

    all_labels = {}
    for label in set_of_all_labels:
        all_labels[label] = {"count": 0, "scores": [0] * num_unique_prompts}

    for sentence_idx, prediction_list in enumerate(counterfactual_preds):
        for label, confidence in prediction_list:
            all_labels[label]["count"] += 1
            all_labels[label]["scores"][sentence_idx] = confidence

    ## at the end of it, add a zero
    total_inputs = len(counterfactual_preds)

    results = {}

    for label, data in all_labels.items():
        normalized_count = data["count"] / num_unique_prompts
        variance = None
        if data["count"] >= 1:
            variance = np.var(data["scores"])  # , ddof=1)

        weight = 1 / softplus(
            variance
        )  # Apply softplus to variance for weight calculation
        average_confidence = np.mean(data["scores"])
        # new_score = normalized_count * weight * average_confidence

        assert normalized_count <= 1.0
        assert average_confidence <= 1.0, f"huh? data['scores'] = {data['scores']}"
        new_score = normalized_count * average_confidence * weight

        results[label] = {
            "Count": data["count"],
            "Normalized Count": normalized_count,
            "Average Confidence": average_confidence,
            "Variance": variance,
            "New Score": new_score,
            "Scores": data["scores"],
            "MMDist": np.max(data["scores"]) - np.min(data["scores"]),
            "CoV": np.std(data["scores"], ddof=0) / np.mean(data["scores"]),
        }

    # Optional: Sort labels based on the new score for better readability
    agg_results = dict(
        sorted(results.items(), key=lambda item: item[1]["New Score"], reverse=True)
    )
    return agg_results


def calculate_persistance(sorted_results, which_score, metric, k, avgconf_thresh=0.05):
    # print("calculate_persistance", which_score)
    # Create a DataFrame from the sorted results
    df = pd.DataFrame.from_dict(sorted_results, orient="index")

    df.reset_index(inplace=True)
    df.columns = [
        "Label",
        "Count",
        "Normalized Count",
        "AvgConf",
        "Variance",
        "Persistance Score",
        "Scores",
        "MMDist",
        "CoV",
    ]

    df_filtered = df[df["AvgConf"] > avgconf_thresh]
    df_filtered.set_index("Label", inplace=True)
    which_score = str(which_score).strip()
    # trim which score

    if str(which_score) == "persistence":
        # print("ws", which_score)

        vals = df_filtered[metric]
        ascending = True
    elif str(which_score) == "fickleness":
        vals = df_filtered[metric]
        ascending = False
        # print("ws", which_score)
    else:
        # print("womp", which_score)
        pass

    # Sort the values before plotting for better visual organization
    vals_sorted = vals.sort_values(ascending=ascending)
    # print("vals_sorted", len(vals_sorted))
    return vals_sorted, df


def show_score(sorted_results, which_score, metric, k, avgconf_thresh=0.05):
    vals_sorted, df = calculate_persistance(
        sorted_results, which_score, metric, k, avgconf_thresh
    )

    # Limit to k
    vals_sorted = vals_sorted.head(k)

    # Plotting the filtered data using a bar graph
    plt.figure(figsize=(10, 6))
    plt.bar(vals_sorted.index, vals_sorted, color="skyblue")
    plt.xlabel("Label")
    plt.ylabel(f"{which_score.capitalize()} Score")
    plt.title(
        f"{which_score.capitalize()} Graph of Top {k} Labels by {metric.capitalize()} (Filtered)"
    )
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()
    return df


def show_what_occurs_with(interest, co_occurrence_matrix, top_k=20):

    cp = co_occurrence_matrix.loc[interest]

    # Filter out labels with zero co-occurrences
    cp = cp[cp > 0]

    # Display the filtered co-occurrences

    # Sort the co-occurrences in descending order and take the top K

    top_co_occurrences = cp.sort_values(ascending=False).head(top_k)
    # print(f"Labels that co-occur with {interest}:\n", top_co_occurrences)

    # Bar plot for top K co-occurrences with 'ponytail'
    plt.figure(figsize=(12, 8))
    top_co_occurrences.plot(kind="bar", color="skyblue")
    plt.title(f"Top {top_k} Labels Co-occurring with {interest}")
    plt.xlabel("Labels")
    plt.ylabel("Co-occurrence Count")
    plt.xticks(rotation=90)
    plt.show()


def filter_df_by_label(df, search_string, exclude_string):
    """
    Filters the DataFrame based on whether the 'label' column contains the given search string as a whole word
    and does not contain the exclude string as a whole word.

    Parameters:
        df (pd.DataFrame): The DataFrame to filter.
        search_string (str): The string to search for in the 'label' column as a whole word.
        exclude_string (str): The string to exclude in the 'label' column as a whole word.

    Returns:
        pd.DataFrame: A filtered DataFrame.
    """
    # Regular expression patterns to match whole words only
    search_pattern = r"\b" + re.escape(search_string) + r"\b"
    exclude_pattern = r"\b" + re.escape(exclude_string) + r"\b"

    # Ensure that the 'label' column is of type string
    # df['label'] = df['concept'].astype(str)

    # Filter to include rows where 'label' contains the search string as a whole word
    include_filter = df["concept"].str.contains(
        search_pattern, case=False, regex=True, na=False
    )

    # Filter to exclude rows where 'label' contains the exclude string as a whole word
    exclude_filter = ~df["concept"].str.contains(
        exclude_pattern, case=False, regex=True, na=False
    )

    # Apply both filters
    filtered_df = df[include_filter & exclude_filter]
    # Filter the DataFrame to only take the first occurrence of each unique combination of 'global_idx', 'prompt', and 'label'
    # filtered_df = filtered_df.drop_duplicates(subset=['global_idx', 'prompt', 'label'], keep='first')
    if len(filtered_df) < 2:
        ## try with the caption itself.
        # Filter to include rows where 'label' contains the search string as a whole word
        include_filter = df["caption"].str.contains(
            search_pattern, case=False, regex=True, na=False
        )

        # Apply both filters
        filtered_df = df[include_filter]

    return filtered_df


def get_clip_distances(unique_labels, my_device):
    if len(unique_labels) == 0:
        return np.zeros((0, 0), dtype=np.float32)

    # Set device and initialize model and tokenizer
    if my_device:
        device = my_device
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        print("CUDA is not available. Using CPU instead.")
        device = torch.device("cpu")
    tokenizer = CLIPTokenizer.from_pretrained("openai/clip-vit-large-patch14")
    print("Using device:", device)
    clip_model = CLIPTextModel.from_pretrained("openai/clip-vit-large-patch14").to(
        device
    )
    print("Model loaded successfully!")

    templates = [
        "a photo of a {}.",
        "a photo of a {}, object",
        "a {}, object",
        "a {}",
        "{}",
        "a blurry photo of a {}.",
        "a black and white photo of a {}.",
        "a low contrast photo of a {}.",
        "a high contrast photo of a {}.",
        "a bad photo of a {}.",
        "a good photo of a {}.",
        "a photo of a small {}.",
        "a photo of a big {}.",
        "a photo of the {}.",
        "a blurry photo of the {}.",
        "a black and white photo of the {}.",
        "a low contrast photo of the {}.",
        "a high contrast photo of the {}.",
        "a bad photo of the {}.",
        "a good photo of the {}.",
        "a photo of the small {}.",
        "a photo of the big {}.",
    ]

    # Function to get average CLIP embeddings using multiple templates
    def get_clip_embedding(label):
        embeddings = []
        for template in templates:
            text = template.format(label)  # Format text with the current template
            inputs = tokenizer(
                text, return_tensors="pt", padding=True, truncation=True
            ).to(device)
            with torch.no_grad():
                outputs = clip_model(**inputs)
            embeddings.append(outputs.pooler_output.squeeze(0).cpu().numpy())
        # Compute the average embedding across all templates
        return np.mean(embeddings, axis=0)

    try:
        clip_label_embeddings = np.load("./clip_embeddings.npy")

    except:

        # Function to get CLIP embeddings
        # def get_clip_embedding(text):
        #    inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True).to(device)
        #    with torch.no_grad():
        #        outputs = clip_model(**inputs)
        #    return outputs.pooler_output.squeeze(0).cpu().numpy()
        # print("Computing CLIP embeddings...")
        # Compute embeddings for each label
        clip_label_embeddings = np.array(
            [get_clip_embedding(label) for label in tqdm(unique_labels)]
        )
    
        # print("Saving CLIP embeddings at ./clip_embeddings.npy")
        # np.save("./clip_embeddings.npy", clip_label_embeddings)

    # Compute cosine similarities and convert to distances
    similarities = cosine_similarity(clip_label_embeddings)
    distances = 1 - similarities  # Cosine distance
    return distances


# Filtering function based on a distance threshold
def filter_pairs(row, label_to_index, distances, THRESHOLD):
    idx1 = label_to_index[row["label1"]]
    idx2 = label_to_index[row["label2"]]
    return distances[idx1, idx2] >= THRESHOLD


####### _ CO OCCUR _ HELPERS #########


def get_middle_quantile_concepts(df, top_percentage, bottom_percentage, which_col):

    concept_counts = df[which_col].value_counts()

    # Calculate the number of concepts to exclude from the top and bottom
    num_concepts = len(concept_counts)
    # print(f"Starting #concepts = {num_concepts}")
    top_exclusion_count = int(num_concepts * top_percentage)
    bottom_exclusion_count = int(num_concepts * bottom_percentage)

    # print("Excluding:")
    # print(f"Top = {top_exclusion_count}\nBottom={bottom_exclusion_count}")
    # Identify the concepts to include (middle 60%)
    middle_concepts = concept_counts.iloc[
        top_exclusion_count : num_concepts - bottom_exclusion_count
    ].index

    # Filter the DataFrame to only include rows with concepts in the middle 60%
    filtered_df = df[df[which_col].isin(middle_concepts)]

    num_concepts = len(filtered_df[which_col].value_counts())
    # print(f"New #concepts = {num_concepts}")
    return filtered_df


def get_cooc_mat(df, which_col):
    # Step 1: Extract all unique labels
    unique_labels = sorted(df[which_col].unique())

    # Step 2: Initialize the co-occurrence matrix
    co_occurrence_matrix = pd.DataFrame(0, index=unique_labels, columns=unique_labels)

    # Step 3: Populate the matrix with co-occurrence counts
    for _, group in tqdm(df.groupby(["prompt", "filename"])):
        labels = group[which_col].tolist()
        # Count each label pair in the group
        for label1, label2 in combinations(labels, 2):
            co_occurrence_matrix.at[label1, label2] += 1
            co_occurrence_matrix.at[label2, label1] += 1

    # Step 4: Calculate diagonal entries
    for label in unique_labels:
        co_occurrence_matrix.at[label, label] = 0  # df[df['concept'] == label].shape[0]

    # Display the matrix
    # print(co_occurrence_matrix)
    return co_occurrence_matrix


def filter_cooc(co_occurrence_matrix, threshold):
    # Calculate the total count for each label by summing the rows and columns
    total_counts = co_occurrence_matrix.sum(axis=0) + co_occurrence_matrix.sum(axis=1)
    # Get the labels that meet the threshold
    labels_to_keep = total_counts[total_counts >= threshold].index
    # Filter the DataFrame to keep only those labels
    filtered_matrix = co_occurrence_matrix.loc[labels_to_keep, labels_to_keep]
    return filtered_matrix


# Generate association rules
def calculate_confidence_lift(df, label1, label2):
    total = df.values.sum()
    support = df.at[label1, label2] / total
    support_label1 = df.loc[label1].sum() / total
    support_label2 = df[label2].sum() / total
    confidence = support / support_label1
    lift = support / (support_label1 * support_label2)
    return support, confidence, lift


def get_high_cooc(filtered_matrix, co_occurrence_matrix, min_cooc_threshold):
    # Find pairs with high co-occurrence counts
    # high_co_occurrence = filtered_matrix[filtered_matrix > 10]  # example threshold
    high_co_occurrence_pairs = filtered_matrix.stack().reset_index()
    high_co_occurrence_pairs.columns = ["label1", "label2", "count"]
    high_co_occurrence_pairs.dropna(inplace=True)  # Remove pairs below the threshold

    count_filtered = high_co_occurrence_pairs[
        high_co_occurrence_pairs["count"] > min_cooc_threshold
    ]

    results = []
    # Iterate over DataFrame rows with tqdm progress bar
    for index, row in tqdm(
        count_filtered.iterrows(), total=count_filtered.shape[0], desc="Processing"
    ):

        # Calculate support, confidence, and lift for each pair
        support, confidence, lift = calculate_confidence_lift(
            co_occurrence_matrix, row["label1"], row["label2"]
        )

        results.append(
            {
                "label1": row["label1"],
                "label2": row["label2"],
                "count": row["count"],
                "support": support,
                "confidence": confidence,
                "lift": lift,
            }
        )

    rules = pd.DataFrame(results)

    return rules


def order_labels(row):
    if row["label1"] > row["label2"]:
        return pd.Series([row["label2"], row["label1"]], index=["label1", "label2"])
    else:
        return pd.Series([row["label1"], row["label2"]], index=["label1", "label2"])


def get_high_3(high_pairs, k):

    high_pairs[["label1", "label2"]] = high_pairs.apply(order_labels, axis=1)
    high_pairs = high_pairs.drop_duplicates(subset=["label1", "label2"])
    top_k_by_lift = high_pairs.sort_values(by="lift", ascending=False).head(k)
    top_k_by_support = high_pairs.sort_values(by="support", ascending=False).head(k)
    top_k_by_confidence = high_pairs.sort_values(by="confidence", ascending=False).head(
        k
    )
    return {
        "lift": top_k_by_lift,
        "support": top_k_by_support,
        "confidence": top_k_by_confidence,
    }


##### Visual Analysis !


def display_cropped_images_in_grid(
    df, label_interest, which_label_extraction, num_cols=10
):
    """
    Displays cropped images in a grid layout with a specified number of columns and dynamically calculated rows.

    Parameters:
        df (pd.DataFrame): DataFrame containing image filenames and bounding boxes.
        base_path (str): Base path where image files are located.
        num_cols (int): Number of columns in the image grid.
    """
    try:
        df["bbox_labels"] = df["bbox_labels"].apply(lambda x: dict(x))
        df["dense_bbox_labels"] = df["dense_bbox_labels"].apply(lambda x: dict(x))
    except:
        df["dense_bbox_labels"] = df["dense_bbox_labels"].apply(ast.literal_eval)
        df["bbox_labels"] = df["bbox_labels"].apply(ast.literal_eval)

    if len(df) > 50:
        df = df.sample(n=50, random_state=3)
    num_images = len(df)
    num_rows = math.ceil(num_images / num_cols)  # Calculate the number of rows needed
    # Determine figure size dynamically
    fig_width = 12  # Fixed width
    fig_height_per_row = 3  # Height per row
    fig_height = (
        num_rows * fig_height_per_row
    )  # Total height based on the number of rows

    # Create subplots with dynamic figure size
    fig, axs = plt.subplots(num_rows, num_cols, figsize=(fig_width, fig_height))
    # Create subplots
    axs = axs.flatten()  # Flatten the array of axes

    for idx, (ax, row) in enumerate(zip(axs, df.itertuples())):
        img_path = row.filename
        dict_bbox_labels = (
            row.dense_bbox_labels
            if "dense" in which_label_extraction
            else row.bbox_labels
        )

        # print(dict_bbox_labels)
        ## get the index of the bounding box that has this
        chosen_idx = random.sample(
            [
                idx
                for idx, label in enumerate(dict_bbox_labels["labels"])
                if label_interest in label.lower()
            ],
            1,
        )[0]
        # print(chosen_idx)
        bbox = dict_bbox_labels["bboxes"][chosen_idx]

        # print(bbox)
        # print('xpath',img_path)
        try:
            fp = (
                "experiments/" + img_path if "experiments" not in img_path else img_path
            )
            with Image.open(fp) as img:
                bbox = tuple(bbox)
                cropped_img = img.crop(bbox)
                ax.imshow(cropped_img)
                # ax.set_title(row.label)
                ax.axis("off")  # Turn off axis

        except Exception as e:
            # print(f"Failed to process image {img_path}: {e}")
            ax.set_visible(False)  # Hide axes if the image fails to load/process

    # Hide any unused axes if the number of images is not a perfect multiple of num_cols
    for remaining_ax in axs[idx + 1 :]:
        remaining_ax.set_visible(False)
    # Adjust spacing to remove white space
    plt.subplots_adjust(wspace=0, hspace=0)
    plt.margins(0, 0)

    plt.show()

def rebin(a, shape):
    sh = shape[0],a.shape[0]//shape[0],shape[1],a.shape[1]//shape[1]
    return a.reshape(sh).mean(-1).mean(1)

def crop_images(
    df_origin, label_interest, which_label_extraction
):
    """
    Crop image to region of interest.

    Parameters:
        df (pd.DataFrame): DataFrame containing image filenames and bounding boxes.
    """
    df = df_origin.copy()

    try:
        df["bbox_labels"] = df["bbox_labels"].apply(lambda x: dict(x))
        df["dense_bbox_labels"] = df["dense_bbox_labels"].apply(lambda x: dict(x))
    except:
        df["dense_bbox_labels"] = df["dense_bbox_labels"].apply(ast.literal_eval)
        df["bbox_labels"] = df["bbox_labels"].apply(ast.literal_eval)

    if len(df) > 10:
        # df = df.sample(n=50, random_state=3)
        df = df.sample(n=10, random_state=3)

    result = []

    for idx, row in enumerate(df.itertuples()):
        img_path = row.filename
        dict_bbox_labels = (
            row.dense_bbox_labels
            if "dense" in which_label_extraction
            else row.bbox_labels
        )

        # print(dict_bbox_labels)
        ## get the index of the bounding box that has this
        chosen_idx = random.sample(
            [
                idx
                for idx, label in enumerate(dict_bbox_labels["labels"])
                if label_interest in label.lower()
            ],
            1,
        )[0]
        # print(chosen_idx)
        bbox = dict_bbox_labels["bboxes"][chosen_idx]

        # print(bbox)
        # print('path',img_path)        
        try:
            fp = (
                "experiments/" + img_path if "experiments" not in img_path else img_path
            )

            img = cv2.imread(fp)

            bbox = tuple(bbox)
            cropped_img = img[int(bbox[1]):int(bbox[3]), int(bbox[0]):int(bbox[2])]
            height, width, channels = cropped_img.shape

            # Resize everything to 100px height
            heightScale = height/100
            resizeWidth = math.floor(width/heightScale)

            cropped_resize = cv2.resize(cropped_img, dsize=(resizeWidth, 100), interpolation=cv2.INTER_AREA)

            result.append(cropped_resize.tolist())
            
        except Exception as e:
            print(f"Failed to process image {img_path}: {e}")

    return result

def get_concept_prompt(df):

    df_group = df.groupby(['concept', 'prompt']).agg({'prompt':["count"]})
    allConcepts = list(set([x[0] for x in df_group.index.tolist()]))
    result = {}
    
    for c in allConcepts:
        promptCount = df_group.loc[c]["prompt"]["count"].to_dict()
        result[c] = promptCount
    # print('result',result)
    return result