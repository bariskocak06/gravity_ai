# Gravity Image AI — Self-Hosted FLUX.1-schnell

Local image generation microservice using **FLUX.1-schnell** via HuggingFace Diffusers.
Generates product images on-premise with NVIDIA GPU.

## Architecture

```
gravity-backend ──> [Bearer token] ──> gravity-image-ai (self-hosted FLUX)
                    POST /api/generate  
                    Returns: base64 PNG images
```

## System Requirements

### Minimum (CPU mode)
- Python 3.12+
- 32GB RAM
- 50GB disk (model cache)
- ~15-20 seconds per image

### Recommended (GPU mode)
- NVIDIA GPU: L4, A10, A30, A40, A100, RTX 4090, etc.
- 16-24GB VRAM
- CUDA 12.1+
- 50GB disk (model cache)
- ~3-5 seconds per image (4-step FLUX schnell)

### Low-VRAM Workaround
Set `ENABLE_CPU_OFFLOAD=true` + `ENABLE_ATTENTION_SLICING=true` to run on 12GB VRAM
(slower: ~10-15 seconds per image).

## Installation

### Option 1: Local Development (Linux)

```bash
cd gravity-image-ai

# Create venv
python3.12 -m venv venv
source venv/bin/activate

# Install deps (PyTorch with CUDA support)
pip install --index-url https://download.pytorch.org/whl/cu121 torch>=2.4.0
pip install -r requirements.txt

# Create .env (see .env.example)
cp .env.example .env
# Edit .env with your HF_TOKEN and INTERNAL_AUTH_TOKEN

# Run dev server
uvicorn app.main:app --host 127.0.0.1 --port 8080 --reload
```

### Option 2: Docker (with GPU)

```bash
# Build image
docker build -t gravity-image-ai:latest .

# Run with GPU support
docker run \
  --gpus all \
  -p 8080:8080 \
  -v hf-cache:/data/hf-cache \
  -e HF_TOKEN=hf_YOUR_TOKEN \
  -e INTERNAL_AUTH_TOKEN=YOUR_SECRET \
  gravity-image-ai:latest
```

### Option 3: Cloud Deployment

Deploy to GPU cloud providers (RunPod, Lambda Labs, Vast.ai, etc.):

1. Build image: `docker build -t gravity-image-ai:latest .`
2. Push to registry: `docker push your-registry/gravity-image-ai:latest`
3. Create instance with NVIDIA GPU (L4/A10/A100)
4. Run container with env vars:
   ```bash
   HF_TOKEN=hf_...
   INTERNAL_AUTH_TOKEN=...
   MODEL_CACHE_DIR=/data/hf-cache
   DEVICE=cuda
   TORCH_DTYPE=bfloat16
   ```

## HuggingFace Model Setup

FLUX.1-schnell is a gated model. Before using:

1. Accept model terms: https://huggingface.co/black-forest-labs/FLUX.1-schnell
   (Click "Agree & access repository")

2. Create API token: https://huggingface.co/settings/tokens
   - Type: "Read"
   - Recommended name: "gravity-ai"

3. Set `HF_TOKEN` env var with your token

## Configuration

All settings via environment variables (see `.env.example`):

| Variable | Default | Notes |
|----------|---------|-------|
| `HF_TOKEN` | (required) | HuggingFace API token |
| `INTERNAL_AUTH_TOKEN` | (required) | Bearer token for backend auth |
| `MODEL_ID` | `black-forest-labs/FLUX.1-schnell` | HuggingFace model ID |
| `MODEL_CACHE_DIR` | `/data/hf-cache` | Persistent cache dir |
| `DEVICE` | `cuda` | Compute device (cuda/cpu/mps) |
| `TORCH_DTYPE` | `bfloat16` | PyTorch dtype (bfloat16/float16/float32) |
| `NUM_INFERENCE_STEPS` | `4` | Diffusion steps (FLUX schnell: 4 is optimal) |
| `GUIDANCE_SCALE` | `0.0` | CFG guidance (FLUX schnell: use 0.0) |
| `REQUEST_TIMEOUT_S` | `120` | Request timeout (seconds) |
| `ENABLE_CPU_OFFLOAD` | `false` | Reduce VRAM (slower) |
| `ENABLE_ATTENTION_SLICING` | `false` | Further VRAM reduction |

## API Reference

### POST /generate

Generate images from text prompt.

**Request:**
```json
{
  "prompt": "A red leather handbag with gold accents",
  "variantCount": 2,
  "aspectRatio": "1:1",
  "seed": 12345
}
```

**Response (200 OK):**
```json
{
  "jobId": "550e8400-e29b-41d4-a716-446655440000",
  "status": "succeeded",
  "results": [
    {
      "imageBase64": "iVBORw0KGgoAAAANS...",
      "mimeType": "image/png",
      "width": 1024,
      "height": 1024,
      "seed": 12345
    }
  ]
}
```

**Error (503 Service Unavailable):**
```json
{
  "detail": "Image service temporarily unavailable"
}
```

**Headers:**
- `Authorization: Bearer INTERNAL_AUTH_TOKEN`

### GET /healthz

Check service status and model readiness.

**Response (200 OK):**
```json
{
  "status": "ok",
  "modelId": "black-forest-labs/FLUX.1-schnell",
  "device": "cuda",
  "pipelineReady": true
}
```

On cold start (model loading):
```json
{
  "status": "loading",
  "modelId": "black-forest-labs/FLUX.1-schnell",
  "device": "cuda",
  "pipelineReady": false
}
```

## Performance

| Scenario | Time | Notes |
|----------|------|-------|
| Cold start | 30-60s | First request: model download + load + warmup |
| Warm inference (GPU) | 3-5s | 4-step FLUX schnell on A100/RTX 4090 |
| Warm inference (CPU) | 15-20s | CPU-only (no GPU) |
| Low-VRAM mode | 10-15s | CPU offload + attention slicing |

## Troubleshooting

### Out of Memory (OOM)

**Problem:** CUDA OOM on large GPU
- Reduce `NUM_INFERENCE_STEPS` (min 1, though quality degrades)
- Set `ENABLE_ATTENTION_SLICING=true`
- Reduce `variant_count` in requests

**Problem:** OOM on 12GB VRAM
- Set `ENABLE_CPU_OFFLOAD=true` + `ENABLE_ATTENTION_SLICING=true`
- Expect slower inference (10-15s per image)
- Consider upgrading GPU or switching to cloud provider with larger GPU

### Model Download Fails

**Problem:** "Failed to load FLUX model"
- Check `HF_TOKEN` is valid and has READ permission
- Verify you accepted model terms at https://huggingface.co/black-forest-labs/FLUX.1-schnell
- Check disk space (need 50GB+ for model cache)
- Check internet connectivity

### Timeout

**Problem:** Request times out (>120s by default)
- Increase `REQUEST_TIMEOUT_S` env var
- Check GPU memory and utilization
- Reduce `NUM_INFERENCE_STEPS` for faster inference

## Development

### Running Tests

```bash
pytest tests/ -v
pytest tests/test_health.py -v
```

### Linting & Type Checking

```bash
ruff check app/
```

### Building Docker Image

```bash
docker build -t gravity-image-ai:latest .
docker run -p 8080:8080 gravity-image-ai:latest
```

## Backend Integration

Backend (`gravity-backend`) calls this service:

```typescript
// Backend service (TypeScript)
const response = await fetch("http://gravity-image-ai:8080/api/generate", {
  method: "POST",
  headers: {
    "Content-Type": "application/json",
    "Authorization": `Bearer ${INTERNAL_AUTH_TOKEN}`,
  },
  body: JSON.stringify({
    prompt: "Red handbag with gold accents",
    variantCount: 3,
    aspectRatio: "4:5",
  }),
});

const { results } = await response.json();
// results[0].imageBase64 → upload to Supabase storage
```

Backend receives **base64-encoded PNG bytes** (not URLs), uploads to Supabase, then returns CDN URL to frontend.

## Monitoring

Check logs:

```bash
# Docker
docker logs container-id -f

# Local
# Logs on stdout; use `LOG_LEVEL=DEBUG` for verbose output
```

Look for:
- `"FLUX pipeline loaded successfully"` → model ready
- `"Image generation succeeded"` → inference working
- `"Inference timeout"` → increase `REQUEST_TIMEOUT_S`

## License

Part of Gravity — Internal use only.
