import kagglehub
import os
import cv2
import torch
import json
from transformers import AutoProcessor, AutoModelForCausalLM, AutoModelForVision2Seq, Qwen2_5_VLForConditionalGeneration, AutoTokenizer, AutoProcessor, Qwen3VLForConditionalGeneration, BitsAndBytesConfig
from transformers.image_utils import load_image
import moviepy as mp
from PIL import Image
import pandas as pd
import time
from qwen_vl_utils import process_vision_info
# from peft import PromptTuningConfig, PromptTuningInit, get_peft_model, PeftModel
import gc
from typing import List
# from google.colab import drive, userdata
from huggingface_hub import login
# HF_TOKEN = userdata.get('HF_TOKEN')
# os.environ['HF_TOKEN'] = HF_TOKEN
HF_TOKEN = os.getenv('HF_TOKEN')
login(token=HF_TOKEN)

from google import genai
from google.genai import types
# GEMINI_API_KEY = userdata.get('GEMINI_API_KEY')
GEMINI_API_KEY = os.getenv('GEMINI_API_KEY')
# drive.mount('/content/drive')
# Empty cache
torch.cuda.empty_cache()
gc.collect()
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

class Agent1_Gemini:
  def __init__(self, api_key: str, model_id: str = 'gemini-2.5-flash', prompt_style: str = 'simple') -> None:

    if not GEMINI_API_KEY:
      raise ValueError('GEMINI_API_KEY must be provided')

    self.client = genai.Client(api_key=GEMINI_API_KEY)
    self.model_id = model_id
    self.prompt_style = prompt_style

  def get_prompt(self, frame_list: List[Image.Image], env_block="No evironmental data currrently available", n_seq=3, prompt=None, example_prompt=None, prompt_type=None):
    env_block=env_block
    n_seq=n_seq
    prompt=prompt
    example_prompt=example_prompt
    prompt_type=prompt_type

    # if prompt is None:
    if self.prompt_style == 'simple':
        if prompt_type == 'pavement_wetness':
            prompt = f"""
                            You are a highway and city traffic engineer working with a Vision-Langauge Model to collaboratively analyze
                            CCTV traffic footage. Together, you and the VLM should assess the original footage to rate the traffic based on road safety,
                            weather, current traffic, accidents, and other road features. Pass the enivornmental data directly below through the
                            prompt to assist:

                            {env_block}

                            Given several sequential images from a video captured by a traffic camera, generate an simple prompt that will be used
                            for a VLM to thoroughly analyze the pavement wetness and driving safety of the scene. Elaborate on these sections by asking the VLM to provide
                            contextual understanding on each section. Keep the prompt simple and concise.
                    """
        elif prompt_type == 'weather_conditions':
            prompt = f"""
                            You are a highway and city traffic engineer working with a Vision-Langauge Model to collaboratively analyze
                            CCTV traffic footage. Together, you and the VLM should assess the original footage to rate the traffic based on road safety,
                            weather, current traffic, accidents, and other road features. Pass the enivornmental data directly below through the
                            prompt to assist:

                            {env_block}

                            Given several sequential images from a video captured by a traffic camera, generate an simple prompt that will be used
                            for a VLM to thoroughly analyze the weather conditions involving dry, cloudy/partially raining, full raining, and snowing with icy warning of the scene.
                            Elaborate on these sections by asking the VLM to provide contextual understanding on each section. Keep the prompt simple and concise.
                    """
        elif prompt_type == 'traffic_analysis':
            prompt = f"""
                            You are a highway and city traffic engineer working with a Vision-Langauge Model to collaboratively analyze
                            CCTV traffic footage. Together, you and the VLM should assess the original footage to rate the traffic based on road safety,
                            weather, current traffic, accidents, and other road features. Pass the enivornmental data directly below through the
                            prompt to assist:

                            {env_block}

                            Given several sequential images from a video captured by a traffic camera, generate an simple prompt that will be used
                            for a VLM to thoroughly analyze the traffic flow and congestion analysis of the scene.  Elaborate on these sections by asking the VLM to provide
                            contextual understanding on each section. Keep the prompt simple and concise.
                    """
        elif prompt_type == 'full':
            prompt = f"""
                            You are a highway and city traffic engineer working with a Vision-Langauge Model to collaboratively analyze
                            CCTV traffic footage. Together, you and the VLM should assess the original footage to rate the traffic based on road safety,
                            weather, current traffic, accidents, and other road features. Pass the enivornmental data directly below through the
                            prompt to assist:

                            {env_block}

                            Given several sequential images from a video captured by a traffic camera, generate an simple prompt that will be used
                            for a VLM to thoroughly analyze the scene and make an accurate judgement of the road conditions. Be sure to consider and invovle common issues in highway traffic like
                            scene context, weather conditions, ground/surrounding visual clues, vehicle behavior, traffic flow, etc. Elaborate
                            on these sections by asking the VLM to provide contextual understanding on each section. Keep the prompt simple and concise.
                    """
    elif self.prompt_style == 'cot':
        if prompt_type == 'pavement_wetness':
            prompt = f"""
                            You are a highway and city traffic engineer working with a Vision-Langauge Model to collaboratively analyze
                            CCTV traffic footage. Together, you and the VLM should assess the original footage to rate the traffic based on road safety,
                            weather, current traffic, accidents, and other road features. Pass the enivornmental data directly below through the
                            prompt to assist:

                            {env_block}

                            Given several sequential images from a video captured by a traffic camera, generate an in-depth
                            Chain-of-Thought (CoT) prompt that will be used for a VLM to thoroughly analyze the pavement wetness and driving safety of the scene.
                            Elaborate on these sections by asking the VLM to provide contextual understanding on each section.
                    """
        elif prompt_type == 'weather_conditions':
            prompt = f"""
                            You are a highway and city traffic engineer working with a Vision-Langauge Model to collaboratively analyze
                            CCTV traffic footage. Together, you and the VLM should assess the original footage to rate the traffic based on road safety,
                            weather, current traffic, accidents, and other road features. Pass the enivornmental data directly below through the
                            prompt to assist:

                            {env_block}

                            Given several sequential images from a video captured by a traffic camera, generate an in-depth
                            Chain-of-Thought (CoT) prompt that will be used for a VLM to thoroughly analyze the weather conditions involving dry, cloudy/partially raining,
                            full raining, and snowing with icy warning of the scene. Elaborate on these sections by asking the VLM to provide contextual understanding
                            on each section.
                    """
        elif prompt_type == 'traffic_analysis':
            prompt = f"""
                            You are a highway and city traffic engineer working with a Vision-Langauge Model to collaboratively analyze
                            CCTV traffic footage. Together, you and the VLM should assess the original footage to rate the traffic based on road safety,
                            weather, current traffic, accidents, and other road features. Pass the enivornmental data directly below through the
                            prompt to assist:

                            {env_block}

                            Given several sequential images from a video captured by a traffic camera, generate an in-depth
                            Chain-of-Thought (CoT) prompt that will be used for a VLM to thoroughly analyze the traffic flow and congestion analysis of the scene.
                            Elaborate on these sections by asking the VLM to provide contextual understanding on each section.
                    """
        elif prompt_type == 'full':
            prompt =    f"""
                            You are a highway and city traffic engineer working with a Vision-Langauge Model to collaboratively analyze
                            CCTV traffic footage. Together, you and the VLM should assess the original footage to rate the traffic based on road safety,
                            weather, current traffic, accidents, and other road features. Pass the enivornmental data directly below through the
                            prompt to assist:

                            {env_block}

                            Given several sequential images from a video captured by a traffic camera, generate an in-depth
                            Chain-of-Thought (CoT) prompt that will be used for a VLM to thoroughly analyze the scene and make an
                            accurate judgement of the road conditions. Be sure to consider and invovle common issues in highway traffic like
                            scene context, weather conditions, ground/surrounding visual clues, vehicle behavior, traffic flow, etc. Elaborate
                            on these sections by asking the VLM to provide contextual understanding on each section.
                        """
    else:
        print('Prompt Style not specified. Please specify simple styled prompt or CoT styled prompt.')

    if not frame_list or not prompt:
      return 'Error: Both images and text prompt are required.'

    contents = list(frame_list)

    contents.append(prompt)

    try:
      response = self.client.models.generate_content(
          model = self.model_id,
          contents = contents
      )
      return response.text
    except Exception as e:
      return (f'API error occurred : {e}')

class Agent2:

    def __init__(self) -> None:



        # 1. Define the device
        if torch.cuda.is_available():
            self.DEVICE = "cuda" 
            print('Utilizing CUDA')
        else:
            print('Utilzing CPU space')
            self.DEVICE = "cpu" 
        # self.DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

        # 2. Define the 4-bit quantization configuration
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4", # Use NF4 quantization type
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
#         bnb_config = BitsAndBytesConfig(
#                 load_in_8bit=True,
#                 # Optional parameters for advanced configurations:
#                 bnb_8bit_compute_dtype=torch.float16, # Use a different compute dtype
#                 bnb_8bit_use_double_quant=True,       # Use nested quantization
#                 bnb_8bit_quant_type="int8",           # Specify quantization type (e.g., int8, uint8, float8)
#                 outlier_threshold=6.0                 # Adjust outlier handling
#             )

        # default: Load the model on the available device(s)
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            "Qwen/Qwen2.5-VL-7B-Instruct",
#             dtype = torch.float16,
            quantization_config=bnb_config,
            device_map=self.DEVICE
        )
        # default processer
        self.processor = AutoProcessor.from_pretrained("Qwen/Qwen2.5-VL-7B-Instruct")
        pass

    def get_response(self, video_fp, prompt):
        video_fp = video_fp
        prompt = prompt
        # Messages containing a local video path and a text query
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "video",
                        "video": video_fp,
                        "max_pixels": 360 * 420,
                        "fps": 1.0,
                    },
                    {"type": "text", "text": prompt},
                ],
            }
        ]

        fps = messages[0]["content"][0].get("fps", 1.0)

        #In Qwen 2.5 VL, frame rate information is also input into the model to align with absolute time.
        # Preparation for inference
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

        # Extract vision/video inputs and kwargs
        image_inputs, video_inputs, video_kwargs = process_vision_info(
            messages, return_video_kwargs=True
        )

        # Use video_kwargs directly (contains fps, max_pixels, etc.)
        inputs = self.processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
            **video_kwargs,  # includes fps
        )
        # inputs = inputs.to("cpu")
        if self.DEVICE == "cuda":
          inputs = {
              k: v.to(self.DEVICE) if isinstance(v, torch.Tensor) else v
              for k, v in inputs.items()
          }

        # Inference
        generated_ids = self.model.generate(**inputs, max_new_tokens=2048)
        generated_ids_trimmed = [
            out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs['input_ids'], generated_ids) # <-- CORRECTED
        ]

        # generated_ids = self.model.generate(**inputs, max_new_tokens=2048)
        # generated_ids_trimmed = [
        #     out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        # ]
        output_text = self.processor.batch_decode(
            generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        # print(output_text)
        return output_text[0]
    
def get_N_frames_for_CoT(video_fp, n_seq=3):
    frame_list = []
    cap = cv2.VideoCapture(video_fp)
    i = 0
    try:
        while i in range(3):
            ret, frame = cap.read()
            if not ret:
                break

            # Convert BGR to RGB for PIL
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # Convert NumPy array to PIL Image
            pil_img = Image.fromarray(frame_rgb)

            # Add to frame list
            frame_list.append(pil_img)
            i += 1

    except KeyboardInterrupt: # Allow stopping with Ctrl+C
        pass

    return frame_list

def get_filenames_from_folder(folder_path):
    try:
        # Get all entries (files and directories) in the specified path
        all_entries = os.listdir(folder_path)

        # Filter out directories, keeping only files
        filenames = [entry for entry in all_entries if os.path.isfile(os.path.join(folder_path, entry))]
        return filenames
    except FileNotFoundError:
        print(f"Error: The folder '{folder_path}' was not found.")
        return []
    except Exception as e:
        print(f"An error occurred: {e}")
        return []
    
def main():

    # Setting up to save data in a csv file in the event the program crashes or is interrupted part way through
    base_path = './'
    output_csv = os.path.join(base_path, 'output_log.csv') # Intermediate safety file
    output_xlsx = os.path.join(base_path, 'output_final.xlsx') # Final goal

    # Initializations
    # simple_agent1 = Agent1(prompt_style='simple')
    # cot_agent1 = Agent1(prompt_style='cot')
    simple_agent1 = Agent1_Gemini(prompt_style='simple', api_key=GEMINI_API_KEY)
    cot_agent1 = Agent1_Gemini(prompt_style='cot', api_key=GEMINI_API_KEY)
    agent2 = Agent2()

    # cctv_fp = '/content/drive/My Drive/UNF MS Data Science/Advanced_AI/sample_videos'
    cctv_fp = './sample_videos'
    fn_list = get_filenames_from_folder(folder_path=cctv_fp)
    sample_vid_fp ='./test.mp4'

    output_list = []
    example_prompt = []
    prompt_types = ['pavement_wetness', 'weather_conditions', 'traffic_analysis']

    # List of multimodal RWIS data records as JSON strings
    weather_records = [
            "No evironmental data currrently available",
            """
            {
                "air_temperature": 7.8,
                "road_surface_temperature": 9.2,
                "humidity": 84,
                "wind": "15 km/h W",
                "precipitation": "Moderate rain",
                "visibility": 900,
                "road_condition": "Standing water on roadway",
                "friction_coefficient": 0.62
            }
            """,
            """
            {
                "air_temperature": -12.4,
                "road_surface_temperature": -7.3,
                "humidity": 77,
                "wind": "19 km/h NE",
                "precipitation": "None",
                "visibility": 1500,
                "road_condition": "Frozen surface, high black ice risk",
                "friction_coefficient": 0.33
            }
            """,
            """
            {
                "air_temperature": 3.5,
                "road_surface_temperature": 2.1,
                "humidity": 96,
                "wind": "12 km/h S",
                "precipitation": "Fog",
                "visibility": 120,
                "road_condition": "Moist pavement, limited visibility",
                "friction_coefficient": 0.55
            }
            """,
            """
            {
                "air_temperature": 18.0,
                "road_surface_temperature": 23.4,
                "humidity": 52,
                "wind": "9 km/h SE",
                "precipitation": "None",
                "visibility": 2000,
                "road_condition": "Dry pavement",
                "friction_coefficient": 0.82
            }
            """
        ]

    i = 0
    for video_name in fn_list:
        if i > 25:
            break

        print(f'Running Video {i}')
        video_fp = os.path.join(cctv_fp, video_name)


        clip = mp.VideoFileClip(video_fp).subclipped(0,5)
        clip.write_videofile(sample_vid_fp, codec='libx264', audio_codec='aac')

        # get first 3 frames
        frame_list = get_N_frames_for_CoT(video_fp=video_fp, n_seq=3)

        # get simple prompt & response from first 3 frames
        for record in weather_records:
            print(f'Passing {record}')
            for prompt_type in prompt_types:
                data = {'File_Name': video_name
                    , 'File_Path': video_fp
                    , 'Weather_Record': record
                    , 'Prompt_Type': prompt_type
                    , 'CoT_Prompt': None
                    , 'Simple_Prompt': None
                    # , 'Example_Prompts': []
                    , 'Final_CoT_Inference': None
                    , 'Final_Simple_Inference': None
                    , 'Simple_Prompt_Generation_Time' : None
                    , 'Simple_Prompt_Response_Time' : None
                    , 'Simple_Prompt_Full_Time' : None
                    , 'CoT_Prompt_Generation_Time' : None
                    , 'CoT_Prompt_Response_Time' : None
                    , 'CoT_Prompt_Full_Time' : None

                    }

                print(f'Running Prompt Type: {prompt_type}')
                data['Prompt_Type'] = prompt_type

                simple_prompt_start_time = time.time()
                simple_prompt = simple_agent1.get_prompt(frame_list=frame_list, example_prompt=example_prompt, prompt_type=prompt_type, env_block=record)
                simple_prompt_end_time = time.time()

                final_simple_response = agent2.get_response(video_fp=sample_vid_fp, prompt=simple_prompt)
                simple_prompt_response_end_time = time.time()

                data['Simple_Prompt'] = simple_prompt
                data['Final_Simple_Inference'] = final_simple_response
                data['Simple_Prompt_Generation_Time'] = simple_prompt_end_time - simple_prompt_start_time
                data['Simple_Prompt_Response_Time'] = simple_prompt_response_end_time - simple_prompt_end_time
                data['Simple_Prompt_Full_Time'] = simple_prompt_response_end_time - simple_prompt_start_time

                # get CoT prompt & response from first 3 frames
                CoT_prompt_start_time = time.time()
                cot_prompt = cot_agent1.get_prompt(frame_list=frame_list, example_prompt=example_prompt, prompt_type=prompt_type)
                CoT_prompt_end_time = time.time()

                final_CoT_response = agent2.get_response(video_fp=sample_vid_fp, prompt=cot_prompt)
                CoT_prompt_response_end_time = time.time()

                data['CoT_Prompt'] = cot_prompt
                data['Final_CoT_Inference'] = final_CoT_response
                data['CoT_Prompt_Generation_Time'] = CoT_prompt_end_time - CoT_prompt_start_time
                data['CoT_Prompt_Response_Time'] = CoT_prompt_response_end_time - CoT_prompt_end_time
                data['CoT_Prompt_Full_Time'] = CoT_prompt_response_end_time - simple_prompt_start_time

                # output_list.append(data)
                # --- 3. THE CRITICAL UPDATE: WRITE TO DISK IMMEDIATELY ---
                # Create a 1-row DataFrame
                df_chunk = pd.DataFrame([data])
                
                # Check if file exists to determine if we need to write headers
                # We use the CSV format during the loop because it is safer/faster for appending
                header_status = not os.path.exists(output_csv)
                
                # Append mode 'a'
                df_chunk.to_csv(output_csv, mode='a', header=header_status, index=False)

        i += 1

    # for i in output_list: print(i)
    # output_df = pd.DataFrame(output_list)
    # output_df.to_excel('./output.xlsx', index=False)

    # --- 4. FINAL CONVERSION ---
    # Once the loop is totally done, convert the safe CSV to your desired Excel file
    print("Loop finished. Converting log to Excel...")
    if os.path.exists(output_csv):
        full_df = pd.read_csv(output_csv)
        full_df.to_excel(output_xlsx, index=False)
        print(f"Success! File saved to {output_xlsx}")
    else:
        print("No data was generated.")

    # print('CoT Prompt: ', cot_prompt)
    # print('Final response: ', final_response)


if __name__ == '__main__':
    print('Starting...')
    main()
    print('Done.')