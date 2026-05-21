# API Reference

## HyphalDream Class

### Constructor

```python
HyphalDream(
    model_name: str = "wan_t2v_1.3b",
    quantization: Optional[str] = None,
    memory_palace_path: Optional[str] = None,
    device: str = "cuda",
    quality_threshold: float = 0.7,
    use_sparse_diffusion: bool = True,
    use_memory_palace: bool = True,
)
```

### Methods

#### generate()
```python
generate(
    prompt: str,
    num_frames: Optional[int] = None,
    height: Optional[int] = None,
    width: Optional[int] = None,
    guidance_scale: Optional[float] = None,
    num_inference_steps: Optional[int] = None,
    seed: Optional[int] = None,
    output_path: Optional[str] = None,
) -> np.ndarray
```

#### save_video()
```python
save_video(
    frames: np.ndarray,
    path: str,
    fps: int = 16,
) -> str
```

#### get_status()
```python
get_status() -> Dict[str, Any]
```

## CLI Commands

```bash
hyphal-dream generate <prompt> [options]
hyphal-dream download --model <name>
hyphal-dream train <video_dir> [options]
hyphal-dream benchmark [options]
hyphal-dream serve [options]
hyphal-dream status
```

## REST API

### POST /generate
Request body:
```json
{
  "prompt": "a cat playing piano",
  "model": "wan_t2v_1.3b",
  "num_frames": 81,
  "height": 480,
  "width": 480,
  "guidance_scale": 5.0,
  "num_inference_steps": 50,
  "seed": 42
}
```

### GET /status/{job_id}
### GET /system/status
### GET /models
### POST /train
