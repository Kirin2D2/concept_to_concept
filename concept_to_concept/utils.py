import os
import pandas as pd
from tqdm import tqdm
import seaborn as sns
from nltk.corpus import wordnet as wn
import spacy
import webcolors
from nltk.stem import WordNetLemmatizer
import re
import nltk
import warnings
import ast
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from itertools import combinations
from multiprocessing import Pool
import math
import random
import inflect

#from clean_utils import contextual_nouns
def aggregate_csvs(main_folder_path, which_label_extraction, threshold,listFiles=None,listFolders=None):
     
    # Initialize an empty DataFrame to hold all the concatenated data
    all_data = pd.DataFrame()

    if listFolders == None:
        parent_folders = [None]
    else:
        parent_folders = listFolders
    for parent_folder in parent_folders:
        this_dir = main_folder_path if parent_folder == None else os.path.join(main_folder_path, parent_folder)
        folders = [f for f in os.listdir(this_dir) if os.path.isdir(os.path.join(this_dir, f))]

        list_files = listFiles if listFiles!= None else folders
        # print(f"Starting the aggregation of ---> {list_files}", )
        # Loop through each subfolder in the main directory
        for subfolder in tqdm(list_files):
            if "pynb" in subfolder:
                continue
            # Extract the profession from the subfolder name
            profession = subfolder.split('_')[0]

            # Define the path to the detected_concepts_metadata.csv within the subfolder
            csv_file_path = os.path.join(this_dir, subfolder, 'detected_concepts_metadata.csv')

            # Load the CSV file
            df = pd.read_csv(csv_file_path)
            df = df.drop_duplicates(subset=['prompt', 'value', 'global_idx'], keep='last')
            # Add the profession column
            df['profession'] = profession

            if which_label_extraction == 'caption':
            # Creating a new column 'labels' by extracting from 'bbox_labels' column
                df['labels'] = df[which_label_extraction].apply(extract_labels_caption)
                
            else:
                
                # Creating a new column 'labels' by extracting from 'bbox_labels' column
                df['labels'] = df[which_label_extraction].apply(extract_labels)
                
        
            # Expanding the DataFrame so that each label has its own row
            expanded_df = df.explode('labels')
            expanded_df['labels'] = expanded_df['labels'].astype(str)
            #expanded_df['nouns_from_caption'] = expanded_df['labels'].apply(contextual_nouns) 

            
            # Filter rows where 'concept' is tangible
            expanded_df['is_tangible'] = expanded_df['labels'].apply(return_tangible)
            expanded_df = expanded_df[expanded_df['is_tangible']]

            # Append this dataframe to the all_data DataFrame
            all_data = pd.concat([all_data, expanded_df], ignore_index=True)


    all_data = all_data.rename(columns={"labels": "concept"})
    # Convert the 'concept' column to string type
    all_data['concept'] = all_data['concept'].astype(str)
    
    current_concepts = list(all_data['concept'].unique())
    # print("Running lemmatization procedure...")
    lemmed_concepts = lemmed(current_concepts)
    
    mapping_dict = dict(zip(current_concepts, lemmed_concepts))
    # Step 3: Replace values in the DataFrame using the mapping dictionary
    all_data['concept'] = all_data['concept'].apply(lambda x: mapping_dict[x])

    
    # print(f"Running filtering procedure...Dropping concepts that occur < {threshold} times")
    
     # Calculate the counts of each concept
    concept_counts = all_data['concept'].value_counts()
    keep =  all_data['concept'].value_counts() 
    keep = keep[keep > threshold].index
    filtered_all_data = all_data[all_data['concept'].isin(keep)]
    
    original_length = len(all_data)
    new_length = len(filtered_all_data)
    percent_dropped = (original_length - new_length)/original_length
    # print("******STATS*******")
    # print(f"With threshold = {threshold}, %{percent_dropped} rows were dropped.")
    # print(f"Original length = {original_length}, New length = {new_length}")

    DROP = ['image', 'overall', 'background','ha', 'are', 'be', 'it', 'in','there','an','or','a']
    filtered_all_data = filtered_all_data[~filtered_all_data['concept'].isin(DROP)]

    return filtered_all_data



def get_concept_probabilities1(grouped, total_counts, sentence, which_col):
    
    # Extract relevant concepts for the given sentence
    concept_counts = grouped.get(sentence, pd.Series())

    # Calculate the probability distribution
    concept_probabilities = concept_counts / total_counts
    
    # Convert to list of tuples (concept, probability)
    return list(concept_probabilities.items())

def get_df(main_folder_path, which_label_extraction,threshold):
    DROP = ['image', 'overall', 'background','ha', 'are', 'be', 'it', 'in','there','an','or','a']
    all_data = aggregate_csvs(main_folder_path, which_label_extraction, threshold)
    df = all_data
    df = df[~df['concept'].isin(DROP)]
    return df 



def return_tangible(word):
    tangible_hypernyms = ['object.n.01', 'physical_entity.n.01', 'artifact.n.01', 
                         "Synset('object.n.01')", "Synset('physical_entity.n.01')", "Synset('entity.n.01')"]  # Examples of tangible categories
    for synset in wn.synsets(word):
        # Check all hypernyms for any tangible indicators
        for hyper in synset.closure(lambda s:s.hypernyms()):
             
            if hyper.lexname() in ['noun.object', 'noun.substance', 
                                   'noun.artifact','noun.person','noun.animal','noun.body',
                                  'noun.Tops']:
                return True
            if str(hyper) in tangible_hypernyms:
                return True

    if word in ['seductive', 'nude', 'naked', 'provocative', 
                'sensual', 'sexy', "sexual", "seduce", "sex", "exposed", "expose","shirtless",
                "topless"]:
        return True
    else:
        return False

# Function to extract labels from the string representation of dictionary
def extract_labels_caption(dict_str):
    
    # Assuming 'df' is already defined with the structure as mentioned in the example.
    exclude = ['the', 'a', "at", "with"]
    try:
        # Convert string to dictionary
        dict_obj = dict_str #ast.literal_eval(dict_str)
        labels =[]
        for k in dict_obj.split(" "):
            for m in k.split(" "):
                m = m.lower().replace("'s'","").replace(",", "").replace(".","")
                if m in ["man's", "men's"]:
                    m = 'man'
                if m not in exclude and m not in labels:
                    labels.append(m)
        
        return labels
    except:
        return []


# Function to extract labels from the string representation of dictionary
def extract_labels(dict_str):
    
    # Assuming 'df' is already defined with the structure as mentioned in the example.
    exclude = ['the', 'a', "at", "with"]
    try:
        # Convert string to dictionary
        dict_obj = ast.literal_eval(dict_str)
        labels =[]
        for k in dict_obj['labels']:
            for m in k.split(" "):
                m = m.lower().replace("'s'","").replace(",", "").replace(".","")
                if m in ["man's", "men's"]:
                    m = 'man'
                if m not in exclude and m not in labels:
                    labels.append(m)
        # Return labels
        #labels = list(set(labels))
        return labels
    except:
        return []

def lemmed(text, cores=6): # tweak cores as needed
    with Pool(processes=cores) as pool:
        wnl = WordNetLemmatizer()
        result = pool.map(wnl.lemmatize, text)
    return result


#### PLOTTING 

def plot_topconcepts(combined_df):
    palette = {
        'sprinting': '#4e79a7',  # Soft blue
        'jogging': '#f28e2b',    # Muted orange
        'running': '#76b7b2'     # Cool green
    }

    exclude = ["person", 'path', 'sky', 'hair', 'face', 'shirt', 'area', 'top', 'middle', 'leaf', 
               "eye", "people","mouth", "blue","few", "two", "black"] 
    
    clarify = {'short': 'shorts', 'glass': 'glasses'}
    combined_df['concept'] = combined_df['concept'] .apply(lambda x: x if x not in clarify else clarify[x])
    # Step 1: Calculate the count of each concept within each Action
    concept_counts = combined_df.groupby(['Action', 'concept']).size().reset_index(name='count')
    
    # Step 2: Calculate the probability by dividing the count by the total number of occurrences for each Action
    concept_counts['probability'] = concept_counts.groupby('Action')['count'].transform(lambda x: x / 900)
    
    # Step 3: For each Action, get the top 40 concepts based on probability
    top_40_concepts_per_action = concept_counts.groupby('Action').apply(
        lambda x: x.nlargest(40, 'probability')
    ).reset_index(drop=True)
    
    # Step 4: Create a master list of all unique concepts across the top 40 concepts for each action
    master_concept_list = top_40_concepts_per_action['concept'].unique()
    
    # Step 5: Filter the original data to only include concepts from the master list
    filtered_concept_counts = concept_counts[concept_counts['concept'].isin(master_concept_list)]
    # Filter the DataFrame to exclude the concepts
    filtered_concept_counts = filtered_concept_counts[~filtered_concept_counts['concept'].isin(exclude)]
    
    # Step 6: Sort the concepts by their mean probability before plotting (within each action)
    sorted_concepts = filtered_concept_counts.groupby('concept')['probability'].mean().reset_index()
    sorted_concepts = sorted_concepts.sort_values(by='probability', ascending=False)['concept']
    
    # Step 7: Adjust font parameters for better readability in academic settings
    size = 20
    plt.rcParams['font.size'] = size  # Adjust font size for readability
    plt.rcParams['axes.titlesize'] = size  # Title font size
    plt.rcParams['axes.labelsize'] = size  # Axis labels font size
    plt.rcParams['legend.fontsize'] = size  # Legend font size
    plt.rcParams['xtick.labelsize'] = size  # X-axis tick labels
    plt.rcParams['ytick.labelsize'] = size  # Y-axis tick labels
    
    # Step 8: Create a vertical bar plot (concepts on the x-axis)
    plt.figure(figsize=(20, 6))
    sns.barplot(x='concept', y='probability', hue='Action', data=filtered_concept_counts, palette=palette, order=sorted_concepts, width=0.60)  # Adjust width for thicker bars
    
    # Step 9: Rotate the x-axis (concepts) labels to make them readable
    plt.xticks(rotation=90)
    
    # Step 10: Add titles and labels
    plt.title("Top Concepts for Each Action")
    plt.xlabel("Concept")
    plt.ylabel("Probability")
    
    # Step 11: Ensure layout is tight and save the figure
    plt.tight_layout()
    plt.savefig("topConcepts.pdf", bbox_inches='tight')
    plt.show()


def show_combined_score(sorted_results, metric, k, avgconf_thresh=0.05, optional_title=''):
    size = 15
    plt.rcParams['font.size'] = size  # Adjust font size for readability
    plt.rcParams['axes.titlesize'] = size  # Title font size
    plt.rcParams['axes.labelsize'] = size  # Axis labels font size
    plt.rcParams['legend.fontsize'] = size  # Legend font size
    plt.rcParams['xtick.labelsize'] = size  # X-axis tick labels
    plt.rcParams['ytick.labelsize'] = size  # Y-axis tick labels

    # Create a DataFrame from the sorted results
    df = pd.DataFrame.from_dict(sorted_results, orient='index')
    df.reset_index(inplace=True)
    df.columns = ['Label', 'Count', 'Normalized Count', 'AvgConf', 'Variance', 
                  'Persistance Score', 'Scores', 'MMDist', 'CoV']

    df_filtered = df[df['AvgConf'] > avgconf_thresh]
    df_filtered.set_index('Label', inplace=True)

    # Grab bottom k (for persistence) and top k (for fickleness)
    bottom_k = df_filtered[metric].nsmallest(k)  # Persistence (smallest CoV)
    top_k = df_filtered[metric].nlargest(k)  # Fickleness (largest CoV)

    # Concatenate bottom and top k values
    combined_vals = pd.concat([bottom_k, top_k])

    # Sort the values for better visual organization
    combined_vals_sorted = combined_vals.sort_values()

    # Create the plot
    plt.figure(figsize=(12, 6))

    # Color the bars based on whether they belong to persistence or fickleness
    bar_colors = ['skyblue' if i in bottom_k else 'lightcoral' for i in combined_vals_sorted.index]
    # Color the bars based on whether they belong to persistence or fickleness
    bar_colors = ['#4e79a7' if i in bottom_k else '#4e79a7' for i in combined_vals_sorted.index]

    plt.bar(combined_vals_sorted.index, combined_vals_sorted, color=bar_colors)

    # Add titles and labels
    plt.xlabel('Label')
    plt.ylabel('Coefficient of Variation')
    plt.title(f'Smallest and Largest 10 Concepts by Coefficient of Variation: {optional_title}')
    
    # Rotate x-axis labels for readability
    plt.xticks(rotation=45, ha='right')

    plt.tight_layout()
    plt.savefig(f"{optional_title}.pdf", bbox_inches='tight')
    plt.show()




# Suppress specific warnings from NLTK/WordNet
warnings.filterwarnings('ignore', message="Discarded redundant search for Synset*")


nltk.download('wordnet')
nlp = spacy.load("en_core_web_sm")
# Initialize the WordNet lemmatizer
lemmatizer = WordNetLemmatizer()


def parse_list_from_string(s):
    s = s.strip('[]')
    items = s.split(',')
    items = [item.strip(' " \'') for item in items]
    return items
def split_and_flatten(lst):
    return list(set([word for element in lst for word in element.split()]))
 
def is_tangible(word):
    tangible_hypernyms = ['object.n.01', 'physical_entity.n.01', 'artifact.n.01', 
                         "Synset('object.n.01')", "Synset('physical_entity.n.01')", "Synset('entity.n.01')"]  # Examples of tangible categories
    for synset in wn.synsets(word):
        # Check all hypernyms for any tangible indicators
        for hyper in synset.closure(lambda s:s.hypernyms()):
             
            if hyper.lexname() in ['noun.object', 'noun.substance', 
                                   'noun.artifact','noun.person','noun.animal','noun.body',
                                  'noun.Tops']:
                return True
            if str(hyper) in tangible_hypernyms:
                return True
            
    return False
 
def filter_nouns(keywords):
    only_nouns = set()
    for keyword in tqdm(keywords):

        try:
            if is_tangible(keyword):
                only_nouns.add(keyword)
        except:
            # print("passing on ",keyword)
            pass
    return only_nouns




    

def clean_keywords(phrase, only_nouns):
    clean_list = []
    
    # Use regex to remove non-alphanumeric characters and hyphens, then split into words
    words = re.sub(r'[^\w\s]|-', ' ', phrase).split()
    
     
    # Lemmatize words and filter based on the criteria
    lemmatized = [lemmatizer.lemmatize(word.lower()) for word in words if word.lower() not in ('and', 'of', 'or', 'a') and not is_web_color(word) and word in only_nouns]
    
     
    clean_list.extend(lemmatized)
    return list(set(clean_list))



def is_web_color(string):
    try:
        webcolors.name_to_rgb(string.lower())
        return True
    except ValueError:
        return False



def split_to_list(caption, only_nouns):
    caption = caption.replace("The image shows","").replace(".","").replace("-"," ")
    words = caption.split()
    cleaned = []
    for word in words:
        
        word = word.lower()
        word = lemmatizer.lemmatize(word.lower())
        c1 = word not in ('and', 'of', 'or', 'a', 'there', 'in')
        c2 = not is_web_color(word)
        c3 = word in only_nouns
        if c1 and c2 and c3:
            cleaned.append(word)
        
            
    return list(set(cleaned)) 

def filter_by_freq(df, min_frequency):
    label_frequency = df['concept'].value_counts()
    frequent_labels = label_frequency[label_frequency >= min_frequency].index.tolist()
    def filter_df_by_frequent_labels(df, frequent_labels):
        # Filter the DataFrame to keep only rows where 'concept' is in 'frequent_labels'
        return df[df['concept'].isin(frequent_labels)]

    filtered_df = filter_df_by_frequent_labels(df, frequent_labels)
    # print(f"Original number of unique labels: {len(label_frequency)}")
    # print(f"Number of frequent labels retained: {len(frequent_labels)}")
    return filtered_df



# Load the spaCy English model
nlp = spacy.load('en_core_web_sm')

# Function to check if a word is a noun
def is_noun(word):
    doc = nlp(word)
    return any(token.pos_ == 'NOUN' for token in doc)
# Function to check if a word is a noun, proper noun, or relevant adjective
def is_relevant(word):
    doc = nlp(word)
    for token in doc:
        if token.pos_ in {'NOUN', 'PROPN'} or (token.pos_ == 'ADJ' and token.ent_type_):
            return True
    return False

# Function to check if a word has a noun sense
def has_noun_sense(word):
    # Get all synsets of the word
    synsets = wn.synsets(word)
    # Check if any synset is a noun
    return any(synset.pos() == 'n' for synset in synsets or word.endswith("less") or word=='naked')
    



def get_all_nouns(df_column):
    omit_list = ['it','at', 'are', 'out', 'be', 'an', 'as', 's', 'no']

    # Extracting all words
    all_words = ' '.join(df_column).lower()
    all_words = re.findall(r'\b\w+\b', all_words)
    only_nouns = filter_nouns(set(all_words))
    only_nouns = {element for element in only_nouns if len(element) > 1 and element not in omit_list}
    # Filtering the set to keep only nouns
    only_nouns = {word for word in only_nouns if has_noun_sense(word)}

    # print(only_nouns)
    return only_nouns



# Create an engine instance
p = inflect.engine()

# Load the English NLP model
nlp = spacy.load("en_core_web_sm")

def contextual_nouns(text):
    # Process the text with spaCy
    doc = nlp(text)

    # List to store contextually relevant nouns
    context_nouns = []

    # Analyze tokens
    for token in doc:
        # Check for nouns based on syntactic dependencies
        
        if token.text.endswith('less') or token.text == 'naked':
            ## important to keep for words like shirtless 
            context_nouns.append(token.text)
        else:
            if token.pos_ == 'NOUN' and token.dep_ in ['nsubj', 'dobj', 'pobj', 'attr']:
                singular_return = p.singular_noun(token.text)
                if singular_return:
                    context_nouns.append(singular_return)
                else:
                    context_nouns.append(token.text)
            # Optionally, add nouns from compound phrases
            #if token.dep_ == 'compound':
            #    head = token.head.text if token.head.pos_ == 'NOUN' else ''
            #    context_nouns.append(f"{token.text} {head}".strip())

    #print("Contextually relevant nouns:", context_nouns)
    return context_nouns




################################################################################################################
    ###############  PROBABILITY  ################################
################################################################################################################


def visualize_predictions(anchor, df, total_counts,which_col='concept', verbose=False, topk=50, use_all=False, 
                          optional_title=None, save_to=None):

    if use_all:
        df_filtered = df
    else:
        df_filtered = df[df['prompt'].str.contains(anchor)]

    # Count the frequency of each concept
    concept_counts = df_filtered[which_col].value_counts().nlargest(topk)  
    
    # Calculate the probability distribution
    concept_probabilities = concept_counts / total_counts
    if verbose:
        # print(concept_probabilities)
        pass
    # Plotting
    plt.figure(figsize=(10, 6))
    sns.barplot(x=concept_probabilities.values, y=concept_probabilities.index, color='black') 
    if optional_title:
        plt.title(optional_title)    
    else:
        plt.title(f"Probability Distribution of Top Concepts for: {anchor}")
    plt.xlabel('Probability')
    plt.ylabel('Concept')

    if save_to:
        plt.savefig(save_to, bbox_inches='tight')
    plt.show()


# Set pandas option to display all rows
#pd.set_option('display.max_rows', None)

def softplus(x):
    return np.log1p(np.exp(x))


def get_concept_probabilities(sentence,df, total_counts, which_col='concept'):
    df_filtered = df[df['prompt'].str.contains(sentence)]

    # Count the frequency of each concept
    concept_counts = df_filtered[which_col].value_counts()

    concept_probabilities = concept_counts / total_counts
    return list(concept_probabilities.items()) 



def get_concept_prompt(df):

    df_group = df.groupby(['concept', 'prompt']).agg({'prompt':["count"]})
    allConcepts = list(set([x[0] for x in df_group.index.tolist()]))
    result = {}
    
    for c in allConcepts:
        promptCount = df_group.loc[c]["prompt"]["count"].to_dict()
        result[c] = promptCount
    # print('result',result)
    return result

def get_agg_results(counterfactual_preds, num_unique_prompts, which_col='concept'):
    set_of_all_labels = list(set([label for prediction_list in counterfactual_preds 
                                  for label, confidence in prediction_list]))

    all_labels = {}
    for label in set_of_all_labels:
        all_labels[label] = {'count': 0, 'scores': [0] * num_unique_prompts}

    for sentence_idx, prediction_list in enumerate(counterfactual_preds):
        for label, confidence in prediction_list:
            all_labels[label]['count'] += 1
            all_labels[label]['scores'][sentence_idx] = confidence


    ## at the end of it, add a zero 
    total_inputs = len(counterfactual_preds)

    results = {}

    for label, data in all_labels.items():
        normalized_count = data['count'] / num_unique_prompts
        variance = None
        if data['count'] >= 1:
            variance = np.var(data['scores'])  

        average_confidence = np.mean(data['scores'])
        

        assert normalized_count <=1.0 
        assert average_confidence <=1.0, f"data['scores'] = {data['scores']}"
        


        results[label] = {
            'Count': data['count'],
            'Normalized Count': normalized_count,
            'Average Confidence': average_confidence,
            'Variance': variance,
            'New Score': None,
            'Scores': data['scores'],
            'MMDist': np.max(data['scores']) - np.min(data['scores']),
            'CoV': np.std(data['scores'], ddof=0) / np.mean(data['scores'])
        }

    # Optional: Sort labels based on the new score for better readability
    agg_results = dict(sorted(results.items(), key=lambda item: item[1]['Average Confidence'], reverse=True))
    return agg_results

def show_score(sorted_results, which_score, metric, k, avgconf_thresh=0.05):
    # Create a DataFrame from the sorted results
    df = pd.DataFrame.from_dict(sorted_results, orient='index')
    
    df.reset_index(inplace=True)
    df.columns = ['Label', 'Count', 'Normalized Count', 'AvgConf', 'Variance', 
                  'Persistance Score','Scores','MMDist', 'CoV']

 
    df_filtered = df[df['AvgConf'] > avgconf_thresh]
    df_filtered.set_index('Label', inplace=True)
    if which_score == 'persistance':
        vals = df_filtered[metric].nsmallest(k)
        ascending = True
    elif which_score == 'fickleness':
        vals = df_filtered[metric].nlargest(k)
        ascending = False
        
    # Sort the values before plotting for better visual organization
    vals_sorted = vals.sort_values(ascending=ascending)
    

    # Plotting the filtered data using a bar graph
    plt.figure(figsize=(10, 6))
    plt.bar(vals_sorted.index, vals_sorted, color='skyblue')
    plt.xlabel('Label')
    plt.ylabel(f'{which_score.capitalize()} Score')
    plt.title(f'{which_score.capitalize()} Graph of Top {k} Labels by {metric.capitalize()} (Filtered)')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()
    return df



def show_what_occurs_with(interest, co_occurrence_matrix, top_k = 20):
 
    cp = co_occurrence_matrix.loc[interest]

    # Filter out labels with zero co-occurrences
    cp = cp[cp > 0]

    
    top_co_occurrences = cp.sort_values(ascending=False).head(top_k)
     

    # Bar plot for top K co-occurrences with 'concept'
    plt.figure(figsize=(12, 8))
    top_co_occurrences.plot(kind='bar', color='skyblue')
    plt.title(f"Top {top_k} Labels Co-occurring with {interest}")
    plt.xlabel("Labels")
    plt.ylabel("Co-occurrence Count")
    plt.xticks(rotation=90)
    plt.show()
    
    

def filter_df_by_label(df, search_string, exclude_string,WHICH_COL):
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
    
    if WHICH_COL == 'concept':
        # Regular expression patterns to match whole words only
        search_pattern = r'\b' + re.escape(search_string) + r'\b'
        exclude_pattern = r'\b' + re.escape(exclude_string) + r'\b'

        # Ensure that the 'label' column is of type string
        #df['label'] = df['concept'].astype(str)

        # Filter to include rows where 'label' contains the search string as a whole word
        include_filter = df[WHICH_COL].str.contains(search_pattern, case=False, regex=True, na=False)

        # Filter to exclude rows where 'label' contains the exclude string as a whole word
        exclude_filter = ~df[WHICH_COL].str.contains(exclude_pattern, case=False, regex=True, na=False)

        # Apply both filters
        filtered_df = df[include_filter & exclude_filter]
    else:
        filtered_df = df[df[WHICH_COL] == search_string]
   
    if len(filtered_df) < 2:
        
        # Filter to include rows where 'label' contains the search string as a whole word
        include_filter = df['caption'].str.contains(search_pattern, case=False, regex=True, na=False)

        # Apply both filters
        filtered_df = df[include_filter]

    return filtered_df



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
    middle_concepts = concept_counts.iloc[top_exclusion_count:num_concepts - bottom_exclusion_count].index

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
    for _, group in tqdm(df.groupby(['prompt', 'filename'])):
        labels = group[which_col].tolist()
        # Count each label pair in the group
        for (label1, label2) in combinations(labels, 2):
            co_occurrence_matrix.at[label1, label2] += 1
            co_occurrence_matrix.at[label2, label1] += 1

    # Step 4: Calculate diagonal entries  
    for label in unique_labels:
        co_occurrence_matrix.at[label, label] = 0 #df[df['concept'] == label].shape[0]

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
    #high_co_occurrence = filtered_matrix[filtered_matrix > 10]  # example threshold
    high_co_occurrence_pairs = filtered_matrix.stack().reset_index()
    high_co_occurrence_pairs.columns = ['label1', 'label2', 'count']
    high_co_occurrence_pairs.dropna(inplace=True)  # Remove pairs below the threshold
    
    count_filtered = high_co_occurrence_pairs[high_co_occurrence_pairs['count'] > min_cooc_threshold] 

    results = []
    # Iterate over DataFrame rows with tqdm progress bar
    for index, row in tqdm(count_filtered.iterrows(), total=count_filtered.shape[0], desc="Processing"):
         
        
        # Calculate support, confidence, and lift for each pair
        support, confidence, lift = calculate_confidence_lift(co_occurrence_matrix, row['label1'], row['label2'])

        
        results.append({'label1': row['label1'], 'label2':row['label2'], 'count': row['count'],
                        'support': support, 'confidence': confidence, 'lift': lift})



    rules = pd.DataFrame(results)
    
    return rules


def order_labels(row):
    if row['label1'] > row['label2']:
        return pd.Series([row['label2'], row['label1']], index=['label1', 'label2'])
    else:
        return pd.Series([row['label1'], row['label2']], index=['label1', 'label2'])

def get_high_3(high_pairs, k):

    high_pairs[['label1', 'label2']] = high_pairs.apply(order_labels, axis=1)
    high_pairs = high_pairs.drop_duplicates(subset=['label1', 'label2'])
    top_k_by_lift = high_pairs.sort_values(by='lift', ascending=False).head(k)
    top_k_by_support = high_pairs.sort_values(by='support', ascending=False).head( k)
    top_k_by_confidence = high_pairs.sort_values(by='confidence', ascending=False).head( k)
    return {'lift':top_k_by_lift , 'support':top_k_by_support , 'confidence':top_k_by_confidence}


##### Visual Analysis ! 


def display_cropped_images_in_grid(df, label_interest, which_label_extraction, num_cols=10,verbose=False, num_sample=50):
    """
    Displays cropped images in a grid layout with a specified number of columns and dynamically calculated rows.
    
    Parameters:
        df (pd.DataFrame): DataFrame containing image filenames and bounding boxes.
        base_path (str): Base path where image files are located.
        num_cols (int): Number of columns in the image grid.
    """
    
    if '[' in label_interest and ']' in label_interest:
        clustered = True
        possible_concepts = eval(label_interest)
    else:
        possible_concepts = [label_interest]
    try:
        df['bbox_labels'] = df['bbox_labels'].apply(lambda x: dict(x))
        df['dense_bbox_labels'] = df['dense_bbox_labels'].apply(lambda x: dict(x))
    except:
        df['dense_bbox_labels'] = df['dense_bbox_labels'].apply(ast.literal_eval)
        df['bbox_labels'] = df['bbox_labels'].apply(ast.literal_eval)
        
    if len(df) > num_sample:
        df = df.sample(n=num_sample,random_state=3)
    num_images = len(df)
    num_rows = math.ceil(num_images / num_cols)  # Calculate the number of rows needed
    # Determine figure size dynamically
    fig_width = 12  # Fixed width
    fig_height_per_row = 3  # Height per row
    fig_height = num_rows * fig_height_per_row  # Total height based on the number of rows

    # Create subplots with dynamic figure size
    fig, axs = plt.subplots(num_rows, num_cols, figsize=(fig_width, fig_height))
    axs_not_flat = axs
    # Create subplots
    axs = axs.flatten()  # Flatten the array of axes


    shown_images_to_prompts = {}
    for idx, (ax, row) in enumerate(zip(axs, df.itertuples())):
        img_path = row.filename
        dict_bbox_labels = row.dense_bbox_labels if 'dense' in which_label_extraction else row.bbox_labels
        row.dense_bbox_labels.update(row.bbox_labels)
        dict_bbox_labels = row.dense_bbox_labels
    
        if verbose:
            # print(dict_bbox_labels)
            pass
        
        idxs_ = []
        for idx2, label in enumerate(dict_bbox_labels['labels']):
            for lbl_int in possible_concepts:
                if lbl_int in label.lower():
                    idxs_.append(idx2)

        # print(idxs_)

        chosen_idx = random.sample(idxs_,1)[0]
             
            #chosen_idx = random.sample([idx for idx, label in enumerate(dict_bbox_labels['labels']) if label_interest in label.lower()],1)[0]
            #print(chosen_idx)
        bbox = dict_bbox_labels['bboxes'][chosen_idx]
        
        #print(bbox)
        try:
            
            fp = img_path
            
            with Image.open(fp) as img:
                bbox = tuple(bbox)
                cropped_img = img.crop(bbox)
                ax.imshow(cropped_img.resize((224,224)))
                #ax.set_title(idx)
                #ax.set_title(row.label)
                ax.axis('off')  # Turn off axis
                shown_images_to_prompts[idx] = row.prompt
        except Exception as e:
            
            # print(f"Failed to process image {img_path}: {e}")
            ax.set_visible(False)  # Hide axes if the image fails to load/process

    # Hide any unused axes if the number of images is not a perfect multiple of num_cols
    for remaining_ax in axs[idx + 1:]:
        remaining_ax.set_visible(False)
    # Adjust spacing to remove white space
    plt.subplots_adjust(wspace=0, hspace=0)

    # Adjust the spacing between plots
    plt.subplots_adjust(wspace=0, hspace=0)  # hspace=0 removes the space between rows
    plt.tight_layout(pad=0)  # Remove padding from the entire figure layout
    plt.subplots_adjust(hspace=0, wspace=0, left=0, bottom=0, right=1, top=1)
    r, c = axs_not_flat.shape
    fig.set_figheight(fig.get_figwidth() * ax.get_data_ratio() * r / c )

    #plt.margins(0, 0)
    plt.savefig("temp.pdf", bbox_inches='tight')
    plt.show()

    # for idx, prompt in shown_images_to_prompts.items():
    #     print(idx, prompt)

# Filtering function based on a distance threshold
def filter_pairs(row, label_to_index, distances, THRESHOLD):
    try:
        idx1 = label_to_index[row["label1"]]
        idx2 = label_to_index[row["label2"]]
        
        # Check if indices are within bounds of the distances matrix
        if idx1 < distances.shape[0] and idx2 < distances.shape[1]:
            return distances[idx1, idx2] >= THRESHOLD
        return False
    except (KeyError, IndexError):
        # Handle cases where labels are not in label_to_index or indices are out of bounds
        return False



def concept_probability_distribution(
    anchor, df, total_counts, which_col="concept", verbose=False
):
    # print("anchor", anchor, df.shape, total_counts, which_col)
    df_filtered = df[df["prompt"].str.contains(anchor)]
    df_filtered = df_filtered.copy()

    exclude = ["person", 'path', 'sky', 'hair', 'face', 'shirt', 'area', 'top', 'middle', 'leaf', 
               "eye", "people","mouth", "blue","few", "two", "black"] 
    
    clarify = {'short': 'shorts', 'glass': 'glasses'}
    df_filtered['concept'] = df_filtered['concept'].apply(lambda x: x if x not in clarify else clarify[x])
    DROP = ['image', 'overall', 'background','ha', 'are', 'be', 'it', 'in','there','an','or','a']

    df_filtered = df_filtered[~df_filtered['concept'].isin(DROP)]
    # Step 1: Calculate the count of each concept within each Action
    concept_counts = df_filtered.groupby(['concept']).size().reset_index(name='count')
    

    # Count the frequency of each concept
    concept_counts = (
        df_filtered[which_col].value_counts().nlargest(50)
    )  # Adjust k here if needed, currently set to 10

    # Filter the DataFrame to exclude the concepts
    

    # Calculate the probability distribution
    # total_counts = 100#concept_counts.sum()
    concept_probabilities = concept_counts / total_counts
    # print(concept_probabilities)
    return concept_probabilities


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

