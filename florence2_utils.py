import os
import pandas as pd
import torch
from tqdm import tqdm 
import requests
from PIL import Image
from transformers import AutoProcessor, AutoModelForCausalLM 

 

CACHE_DIR = "./"

class ResponseGenerator:
    def __init__(self, save_dir, type_of_forward):
        self.image_metadata_path = save_dir + '/images_metadata.csv'
        self.responses_csv_path = save_dir + '/detected_concepts_metadata.csv'
        
        self.cache_dir = CACHE_DIR
 
        self.load_florence2()
        self.ensure_directories_exist()
        self.type_of_forward = type_of_forward

    def ensure_directories_exist(self):
        # Create directory if it does not exist
        os.makedirs(os.path.dirname(self.responses_csv_path), exist_ok=True)
        # Create a new CSV if it does not exist
        if not os.path.isfile(self.responses_csv_path):
            columns = ['prompt', 'value', 'seed', 'filename','global_idx', 'caption', 'bbox_labels',"dense_bbox_labels"] 
            pd.DataFrame(columns=columns).to_csv(self.responses_csv_path, index=False)

     
    def load_florence2(self):
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32

        self.pipe = AutoModelForCausalLM.from_pretrained("microsoft/Florence-2-large", 
                                                     torch_dtype=torch_dtype, 
                                                     trust_remote_code=True,
                                                    cache_dir=self.cache_dir).to(device).eval()
        self.processor = AutoProcessor.from_pretrained("microsoft/Florence-2-large", 
                                                  trust_remote_code=True,
                                                 cache_dir=self.cache_dir)


     
    def generate_responses(self):
        # Load the existing DataFrame with image metadata
        df = pd.read_csv(self.image_metadata_path)
        for s, row in tqdm(df.iterrows()):
            
            self.forward_florence2(row)

    def run_example(self, image, task_prompt, text_input=None):
        if text_input is None:
            prompt = task_prompt
        else:
            prompt = task_prompt + text_input
        inputs = self.processor(text=prompt, images=image, return_tensors="pt").to('cuda', torch.float16)
        generated_ids = self.pipe.generate(
          input_ids=inputs["input_ids"].cuda(),
          pixel_values=inputs["pixel_values"].cuda(),
          max_new_tokens=1024,
          early_stopping=False,
          do_sample=False,
          num_beams=3,
        )
        generated_text = self.processor.batch_decode(generated_ids, skip_special_tokens=False)[0]
        parsed_answer = self.processor.post_process_generation(
            generated_text, 
            task=task_prompt, 
            image_size=(image.width, image.height)
        )

        return parsed_answer
    
    def forward_florence2(self, row_data):
        
        image_path = row_data['filename']
        image = Image.open(image_path)
        metadata = []
        
        if self.type_of_forward == 'caption_grounding':
            with torch.no_grad():
                task_prompt = '<MORE_DETAILED_CAPTION>'
                results = self.run_example(image, task_prompt)
                text_input = results[task_prompt]
                task_prompt = '<CAPTION_TO_PHRASE_GROUNDING>'
                results = self.run_example(image, task_prompt, text_input)
                results['<MORE_DETAILED_CAPTION>'] = text_input
            
                metadata.append({
                "prompt": row_data['prompt'],
                "value": row_data['value'],
                "seed": row_data['seed'],
                "filename": row_data['filename'],
                "global_idx": row_data['global_idx'],
                "caption": results['<MORE_DETAILED_CAPTION>'],
                f"bbox_labels": results['<CAPTION_TO_PHRASE_GROUNDING>'],
                "dense_bbox_labels": None

            })
        elif self.type_of_forward == 'dense_detection':
            
            with torch.no_grad():
                task_prompt = "<DENSE_REGION_CAPTION>"
                results = self.run_example(image, task_prompt)
            
            
                metadata.append({
                "prompt": row_data['prompt'],
                "value": row_data['value'],
                "seed": row_data['seed'],
                "filename": row_data['filename'],
                "global_idx": row_data['global_idx'],
                "caption": None,
                "bbox_labels": None,
                f"dense_bbox_labels": results[task_prompt],

            })
                
        elif self.type_of_forward == 'combo':
            
            with torch.no_grad():
                
                task_prompt = '<MORE_DETAILED_CAPTION>'
                results = self.run_example(image, task_prompt)
                text_input = results[task_prompt]
                
                task_prompt = '<CAPTION_TO_PHRASE_GROUNDING>'
                results = self.run_example(image, task_prompt, text_input)
                results['<MORE_DETAILED_CAPTION>'] = text_input
                
                
                task_prompt = "<DENSE_REGION_CAPTION>"
                results_dense = self.run_example(image, task_prompt)
            
            
                metadata.append({
                "prompt": row_data['prompt'],
                "value": row_data['value'],
                "seed": row_data['seed'],
                "filename": row_data['filename'],
                "global_idx": row_data['global_idx'],
                "caption": results['<MORE_DETAILED_CAPTION>'],
                f"bbox_labels": results['<CAPTION_TO_PHRASE_GROUNDING>'],
                "dense_bbox_labels": results_dense["<DENSE_REGION_CAPTION>"]

            })
                
        else:
            print("ERROR")
            return 
            
        self.save_metadata(metadata)
 

    def save_metadata(self, metadata):
        # Save the generated metadata to a CSV
        df_new = pd.DataFrame(metadata)
        df_new.to_csv(self.responses_csv_path, mode='a', header=False, index=False)


