import os
import torch
import runpod
import boto3
from diffusers import WanPipeline, AutoencoderKLWan
from diffusers.utils import export_to_video
import tempfile
import uuid

# Config
dtype = torch.bfloat16
device = "cuda"
model_id = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"
hf_token = os.getenv("HUGGINGFACE_TOKEN")

# S3 setup
s3 = boto3.client(
    "s3",
    aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
    aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY"),
    region_name=os.getenv("AWS_REGION", "us-east-1")
)
bucket_name = os.getenv("S3_BUCKET")

# Load model
vae = AutoencoderKLWan.from_pretrained(
    model_id,
    subfolder="vae",
    torch_dtype=torch.float32,
    use_auth_token=hf_token
)
pipe = WanPipeline.from_pretrained(
    model_id,
    vae=vae,
    torch_dtype=dtype,
    use_auth_token=hf_token
)
pipe.to(device)


def generate_video(prompt, negative_prompt, height, width, num_frames, num_inference_steps, guidance_scale):
    """Generate video and return file path."""
    output = pipe(
        prompt=prompt,
        negative_prompt=negative_prompt,
        height=height,
        width=width,
        num_frames=num_frames,
        guidance_scale=guidance_scale,
        num_inference_steps=num_inference_steps,
    ).frames[0]

    tmp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
    export_to_video(output, tmp_file.name, fps=24)
    return tmp_file.name


def upload_to_s3(file_path):
    """Upload file to S3 and return signed URL."""
    file_key = f"videos/{uuid.uuid4().hex}.mp4"
    s3.upload_file(file_path, bucket_name, file_key, ExtraArgs={"ContentType": "video/mp4"})

    # Generate presigned URL (default 1 hour)
    url = s3.generate_presigned_url(
        "get_object",
        Params={"Bucket": bucket_name, "Key": file_key},
        ExpiresIn=3600
    )
    return url


def handler(event):
    prompt = event["input"].get("prompt", "A cat playing piano on stage")
    negative_prompt = event["input"].get("negative_prompt", "")
    height = int(event["input"].get("height", 704))
    width = int(event["input"].get("width", 1280))
    num_frames = int(event["input"].get("num_frames", 121))
    num_inference_steps = int(event["input"].get("num_inference_steps", 50))
    guidance_scale = float(event["input"].get("guidance_scale", 5.0))

    video_path = generate_video(
        prompt, negative_prompt, height, width,
        num_frames, num_inference_steps, guidance_scale
    )

    url = upload_to_s3(video_path)
    os.remove(video_path)

    return {"video_url": url}


# Start RunPod serverless
runpod.serverless.start({"handler": handler})
