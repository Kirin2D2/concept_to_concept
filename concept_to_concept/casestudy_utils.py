import pandas as pd
import ast
from nltk.corpus import wordnet as wn
import os
import tqdm


def return_tangible(word):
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


# Function to extract labels from the string representation of dictionary
def extract_labels(dict_str):

    # Assuming 'df' is already defined with the structure as mentioned in the example.
    exclude = ["the", "a", "at", "with"]
    try:
        # Convert string to dictionary
        dict_obj = ast.literal_eval(dict_str)
        labels = []
        for k in dict_obj["labels"]:
            for m in k.split(" "):
                m = m.lower().replace("'s'", "")
                if m in ["man's", "men's"]:
                    m = "man"
                if m not in exclude and m not in labels:
                    labels.append(m)
        # Return labels
        # labels = list(set(labels))
        return labels
    except:
        return []


def aggregate_csvs(main_folder_path, which_label_extraction, threshold, listFiles=None):

    # Initialize an empty DataFrame to hold all the concatenated data
    all_data = pd.DataFrame()

    list_files = listFiles if listFiles != None else os.listdir(main_folder_path)
    # print(
    #     f"Starting the aggregation of ---> {main_folder_path}",
    # )
    # Loop through each subfolder in the main directory
    for subfolder in tqdm.tqdm(list_files):
        if "pynb" in subfolder or ".DS_Store" in subfolder:
            continue
        # Extract the profession from the subfolder name
        profession = subfolder.split("_")[0]
        # if 'police' in profession or '.ipynb' in subfolder:
        #    continue
        # Define the path to the detected_concepts_metadata.csv within the subfolder
        csv_file_path = os.path.join(
            main_folder_path, subfolder, "detected_concepts_metadata.csv"
        )

        # Load the CSV file
        df = pd.read_csv(csv_file_path)
        df = df.drop_duplicates(subset=["prompt", "value", "global_idx"], keep="last")
        # Add the profession column
        df["profession"] = profession

        # Creating a new column 'labels' by extracting from 'bbox_labels' column
        df["labels"] = df[which_label_extraction].apply(extract_labels)

        # Expanding the DataFrame so that each label has its own row
        expanded_df = df.explode("labels")
        expanded_df["labels"] = expanded_df["labels"].astype(str)
        # expanded_df['nouns_from_caption'] = expanded_df['labels'].apply(contextual_nouns)

        # Filter rows where 'concept' is tangible
        expanded_df["is_tangible"] = expanded_df["labels"].apply(return_tangible)
        expanded_df = expanded_df[expanded_df["is_tangible"]]

        # Append this dataframe to the all_data DataFrame
        all_data = pd.concat([all_data, expanded_df], ignore_index=True)

    # Save the concatenated DataFrame to a new CSV file
    # all_data.to_csv('concatenated_data.csv', index=False)

    all_data = all_data.rename(columns={"labels": "concept"})
    # Convert the 'concept' column to string type
    all_data["concept"] = all_data["concept"].astype(str)

    # Calculate the counts of each concept
    concept_counts = all_data["concept"].value_counts()

    # Filter to get only concepts with counts 5 or more
    concepts_to_keep = concept_counts[concept_counts >= threshold].index

    # Filter the original DataFrame to keep only those rows
    filtered_all_data = all_data[all_data["concept"].isin(concepts_to_keep)]

    original_length = len(all_data)
    new_length = len(filtered_all_data)
    percent_dropped = (original_length - new_length) / original_length

    return all_data


def get_concept_probabilities1(grouped, total_counts, sentence, which_col):

    # Extract relevant concepts for the given sentence
    concept_counts = grouped.get(sentence, pd.Series())

    # Calculate the probability distribution
    concept_probabilities = concept_counts / total_counts

    # Convert to list of tuples (concept, probability)
    return list(concept_probabilities.items())
