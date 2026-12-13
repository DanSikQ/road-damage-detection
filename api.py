import base64
import io
import logging
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Lock

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from PIL import Image, ImageOps, UnidentifiedImageError
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
WEIGHTS = Path(os.getenv('MODEL_PATH', str(ROOT / 'models/road_damage_final.pt')))
RUN_ID = os.getenv('MODEL_RUN_ID', '3fd9261b86454c88a3e3803d8dd7430b')
DEVICE = os.getenv('DEVICE', 'cpu')
MAX_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 20_000_000
ALLOWED_FORMATS = {'JPEG', 'PNG', 'WEBP'}
CLASS_NAMES = {0: 'longitudinal_crack', 1: 'transverse_crack', 2: 'alligator_crack', 3: 'pothole'}
logger = logging.getLogger('uvicorn.error')
lock = Lock()


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = None
    try:
        if not WEIGHTS.is_file():
            raise FileNotFoundError(WEIGHTS)
        model = YOLO(str(WEIGHTS))
        if model.task != 'detect' or dict(model.names) != CLASS_NAMES:
            raise ValueError('Unexpected model task or class mapping')
        # Readiness includes a successful inference, not just file existence.
        model.predict(Image.new('RGB', (640, 640)), imgsz=640,
                      device=DEVICE, verbose=False)
        app.state.model = model
        logger.info('Model ready: %s (%s)', WEIGHTS, DEVICE)
    except Exception:
        logger.exception('Model initialization failed')
    yield
    app.state.model = None


app = FastAPI(title='Road Damage Detection API', version='1.0.0', lifespan=lifespan)


@app.get('/', include_in_schema=False)
def home():
    return FileResponse(ROOT / 'index.html', media_type='text/html')


@app.get('/health')
def health():
    if app.state.model is None:
        raise HTTPException(503, 'Model is not ready')
    return {'status': 'ok', 'model_ready': True, 'model': WEIGHTS.name,
            'device': DEVICE, 'run_id': RUN_ID}


def decode_image(raw: bytes) -> Image.Image:
    if not raw:
        raise HTTPException(400, 'Empty image file')
    if len(raw) > MAX_BYTES:
        raise HTTPException(413, 'Image exceeds 10 MiB')
    try:
        with Image.open(io.BytesIO(raw)) as img:
            if img.format not in ALLOWED_FORMATS:
                raise HTTPException(415, 'Supported formats: JPEG, PNG, WEBP')
            if img.width * img.height > MAX_PIXELS:
                raise HTTPException(413, 'Image exceeds 20 megapixels')
            if getattr(img, 'is_animated', False):
                raise HTTPException(415, 'Animated images are not supported')
            img.load()
            return ImageOps.exif_transpose(img).convert('RGB')
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError) as exc:
        raise HTTPException(400, 'Invalid or corrupted image') from exc
    except Image.DecompressionBombError as exc:
        raise HTTPException(413, 'Image dimensions are too large') from exc


@app.post('/predict')
def predict(file: UploadFile = File(...),
            conf: float = Query(0.25, ge=0.01, le=1.0),
            render: bool = Query(False)):
    model = app.state.model
    try:
        if model is None:
            raise HTTPException(503, 'Model is not ready')
        image = decode_image(file.file.read(MAX_BYTES + 1))
    finally:
        file.file.close()

    start = time.perf_counter()
    try:
        # One shared YOLO instance: serialize inference across requests.
        with lock:
            result = model.predict(image, imgsz=640, conf=conf,
                                   device=DEVICE, verbose=False)[0]
            boxes = result.boxes
            detections = []
            if boxes is not None:
                for coords, score, cls in zip(boxes.xyxy.cpu().tolist(),
                                              boxes.conf.cpu().tolist(),
                                              boxes.cls.cpu().tolist()):
                    class_id = int(cls)
                    detections.append({
                        'class_id': class_id,
                        'class_name': result.names[class_id],
                        'confidence': round(float(score), 6),
                        'bbox': [round(float(v), 2) for v in coords],
                    })
            output = {
                'model': WEIGHTS.name, 'run_id': RUN_ID,
                'image_width': image.width, 'image_height': image.height,
                'confidence_threshold': conf, 'bbox_format': 'xyxy_pixels',
                'count': len(detections), 'detections': detections,
            }
            if render:
                buffer = io.BytesIO()
                Image.fromarray(result.plot()[:, :, ::-1]).save(buffer, format='JPEG', quality=90)
                output['image_base64'] = base64.b64encode(buffer.getvalue()).decode('ascii')
        output['processing_ms'] = round((time.perf_counter() - start) * 1000, 2)
        return output
    except Exception as exc:
        logger.exception('Prediction failed')
        raise HTTPException(500, 'Model prediction failed') from exc
