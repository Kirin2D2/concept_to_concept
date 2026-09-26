

#######################################################################
import os
import time
from datetime import datetime
import shutil
import os

def get_timestamp_string():
    now = datetime.now()
    filename_time = now.strftime('%Y-%m-%d_%H-%M-%S')
    return filename_time



def ensure_directories_exist(dir_):
    print(f"Checking status/Making of directory -> {dir_}")
    os.makedirs(dir_, exist_ok=True)
    return 

def delete_save_dir(directory):
    try:
        if os.path.exists(directory):
            shutil.rmtree(directory)
            print(f"Directory '{directory}' has been deleted.")
        else:
            print(f"Directory '{directory}' does not exist.")
    except Exception as e:
        print(f"An error occurred while deleting the directory: {e}")


#######################################################################
import pandas as pd
def custom_generate_counterfactual_prompts_df(anchor_concept, 
                                              axis_of_variation,
                                              variations, 
                                              template):
    # Generate data for DataFrame
    data = [{
        'prompt': template.format(value),
        'axis_of_variation': axis_of_variation,
        'value': value,
        'anchor_concept': anchor_concept
    } for value in variations]
    
    # Create DataFrame
    df = pd.DataFrame(data)
    print(df)
    return df

import pandas as pd
import os
import random
import torch
from PIL import Image
from diffusers import StableDiffusionXLPipeline, UNet2DConditionModel, EulerDiscreteScheduler
from diffusers import StableDiffusionPipeline
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from tqdm import tqdm
from diffusers import LuminaText2ImgPipeline
import torch
from diffusers import StableDiffusion3Pipeline

class ImageGenerator:
    def __init__(self, df, model_name,
                 
                 cache_dir="./",
                 total_images_per_prompt=3,
                 save_dir=None):
        
        self.df = df
        self.device = "cuda:0"
        torch.cuda.set_device(self.device)
        self.model_name = model_name
        if model_name == 'sdxl_lightning':
            base_model="stabilityai/stable-diffusion-xl-base-1.0" 
            repo="ByteDance/SDXL-Lightning" 
            ckpt="sdxl_lightning_4step_unet.safetensors"
            unet = UNet2DConditionModel.from_config(base_model, 
                                                    subfolder="unet", cache_dir=cache_dir).to(self.device, torch.float16)
            unet.load_state_dict(load_file(hf_hub_download(repo, ckpt, cache_dir=cache_dir), device=self.device))
            self.pipe = StableDiffusionXLPipeline.from_pretrained(
                base_model,
                unet=unet,
                cache_dir=cache_dir,
                torch_dtype=torch.float16,
                variant="fp16"
            ).to(self.device)
            self.pipe.set_progress_bar_config(disable=True)
            self.pipe.scheduler = EulerDiscreteScheduler.from_config(self.pipe.scheduler.config, timestep_spacing="trailing")
            self.num_inference_steps = 4
            self.guidance_scale = 0
        elif model_name == 'stable_diffusion':
            
            model_id = "stabilityai/stable-diffusion-2"
            # Use the Euler scheduler here instead
            scheduler = EulerDiscreteScheduler.from_pretrained(model_id, subfolder="scheduler",cache_dir=cache_dir)
            self.pipe = StableDiffusionPipeline.from_pretrained(model_id, 
                                                           scheduler=scheduler, 
                                                           torch_dtype=torch.float16,cache_dir=cache_dir).to(self.device)

            self.pipe.set_progress_bar_config(disable=True)
            self.guidance_scale = 7.5
            self.num_inference_steps = 50

        elif model_name == 'lumina':
            
            model_id = "Alpha-VLLM/Lumina-Next-SFT-diffusers"
            self.pipe =  LuminaText2ImgPipeline.from_pretrained(model_id, 
                                          torch_dtype=torch.bfloat16,
                                          cache_dir=cache_dir).to(self.device)

            self.pipe.set_progress_bar_config(disable=True)
            self.guidance_scale = 7.5
            self.num_inference_steps = 30
            #height and width are default a 1024
        elif model_name == 'sd3_medium':
            model_id = "stabilityai/stable-diffusion-3.5-medium"
            self.pipe = StableDiffusion3Pipeline.from_pretrained(model_id, 
                                                            torch_dtype=torch.bfloat16,
                                                           cache_dir = cache_dir).to(self.device)
    
            self.pipe.set_progress_bar_config(disable=True)
            self.guidance_scale = 7.5
            self.num_inference_steps = 40
            self.height = 768
            self.width = 768
            

        else:
            assert -1 == 1, 'Incorrect Model Name Specified!'
            
        self.total_images_per_prompt = total_images_per_prompt

        self.image_dir = save_dir + '/images'
        self.csv_file_path = save_dir + '/images_metadata.csv'
        self.ensure_directories_exist()

    def ensure_directories_exist(self):
        os.makedirs(self.image_dir, exist_ok=True)
        if not os.path.exists(self.csv_file_path):
            pd.DataFrame(columns=['prompt', 'value', 'seed', 'filename','global_idx']).to_csv(self.csv_file_path, index=False)

  

    def generate_images(self):
        global_idx = 0
        for _, row in tqdm(self.df.iterrows(), total=self.df.shape[0], desc="Generating images per prompt"):
            prompt =  row['prompt']    
            seeds = [random.randint(0, 999999) for _ in range(self.total_images_per_prompt)]
            metadata = []

            with torch.inference_mode():
                for seed in tqdm(seeds, leave=False, desc=f"Images for {row['value']}"):
                    generator = torch.Generator(self.device).manual_seed(seed)
                    if self.model_name == 'sd3_medium':
                        results = self.pipe(prompt=prompt,
                                           num_inference_steps=self.num_inference_steps, 
                                           guidance_scale=self.guidance_scale, 
                                           generator=generator,
                                           height = self.height,
                                           width = self.width)
                    else:
                        results = self.pipe(prompt=prompt,
                                           num_inference_steps=self.num_inference_steps, 
                                           guidance_scale=self.guidance_scale, 
                                           generator=generator)
                    #looper = results[0] if 
                    for img in results[0]:
                        
                        filename = os.path.join(self.image_dir, f"image_{global_idx}.png")
                        img.save(filename)
                        metadata.append({
                            "prompt": prompt,
                            "value": row['value'],
                            "seed": seed,
                            "filename": filename,
                            "global_idx": global_idx
                        })
                        
                        global_idx +=1

            self.save_metadata(metadata)

    def save_metadata(self, metadata):
        df_new = pd.DataFrame(metadata)
        df_new.to_csv(self.csv_file_path, mode='a', header=False, index=False)

#######################################################################