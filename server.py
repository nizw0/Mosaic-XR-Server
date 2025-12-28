import asyncio
import json
import queue
import ssl
import time

import torch
from aiohttp import web
from aiortc import (
    MediaStreamTrack,
    RTCConfiguration,
    RTCIceCandidate,
    RTCIceServer,
    RTCPeerConnection,
    RTCSessionDescription,
)
from aiortc.contrib.media import MediaBlackhole
from av import VideoFrame
from ultralytics import YOLO

from logger import get_logger

# Initialize logger
logger = get_logger("WebRTC_Server")

# Configure WebRTC to use STUN server
RTC_CONFIG = RTCConfiguration([RTCIceServer(urls=["stun:stun.l.google.com:19302"])])

MODEL = "./models/yolov8x-oiv7.pt"
CLASSIFICATION_MODEL = "./models/best6.pt"  # Classification model for second stage
MAX_MODEL_INSTANCES = 4  # Number of model instances in the pool
ENABLE_CLASSIFICATION = True  # Enable second-stage classification

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
logger.info(f"Using device: {device}")

# Model pools for thread-safe concurrent inference
detection_model_pool = queue.Queue()
classification_model_pool = queue.Queue()
detection_class_names = None
classification_class_names = None

pcs = {}
shutdown_tasks = []  # Tasks for graceful shutdown


def get_model_from_pool(pool_type="detection"):
    pool = (
        detection_model_pool if pool_type == "detection" else classification_model_pool
    )
    try:
        return pool.get_nowait()
    except queue.Empty:
        logger.warning(f"No available {pool_type} model in pool, waiting...")
        return pool.get()  # Wait for available model


def return_model_to_pool(model, pool_type="detection"):
    pool = (
        detection_model_pool if pool_type == "detection" else classification_model_pool
    )
    if model is not None:
        pool.put(model)


def decide_classification_needed(detection):
    if not ENABLE_CLASSIFICATION:
        return False

    class_id = detection["class_id"]
    confidence = detection["confidence"]

    # Example logic: classify if detected class is 193 (flag) with high confidence
    if class_id == 193 and confidence > 0.5:
        return True

    # Add more rules as needed
    # if class_id in [other_ids]:
    #     return True

    return False


def classify_object(img, bbox):
    try:
        # Convert center format to corner format and crop
        x_center, y_center = bbox["x"], bbox["y"]
        w, h = bbox["width"], bbox["height"]
        x1 = max(0, int(x_center - w / 2))
        y1 = max(0, int(y_center - h / 2))
        x2 = min(img.shape[1], int(x_center + w / 2))
        y2 = min(img.shape[0], int(y_center + h / 2))

        cropped = img[y1:y2, x1:x2]

        if cropped.size == 0:
            return None

        # Get classification model from pool
        model = get_model_from_pool("classification")

        try:
            # Run classification
            results = model(cropped, verbose=False)

            if results and len(results) > 0:
                result = results[0]

                # Handle classification model output (probs for classifier)
                if hasattr(result, "probs") and result.probs is not None:
                    top1_idx = result.probs.top1
                    top1_conf = float(result.probs.top1conf)

                    class_name = (
                        classification_class_names.get(top1_idx, f"class_{top1_idx}")
                        if classification_class_names
                        else f"class_{top1_idx}"
                    )

                    return {
                        "class_id": int(top1_idx),
                        "class_name": class_name,
                        "confidence": top1_conf,
                    }
                # Handle detection model output (boxes for detector)
                elif (
                    hasattr(result, "boxes")
                    and result.boxes is not None
                    and len(result.boxes) > 0
                ):
                    boxes = result.boxes
                    best_idx = torch.argmax(boxes.conf)

                    cls = int(boxes.cls[best_idx].cpu().numpy())
                    conf = float(boxes.conf[best_idx].cpu().numpy())
                    class_name = (
                        classification_class_names.get(cls, f"class_{cls}")
                        if classification_class_names
                        else f"class_{cls}"
                    )

                    return {
                        "class_id": cls,
                        "class_name": class_name,
                        "confidence": conf,
                    }

            return None

        finally:
            return_model_to_pool(model, "classification")

    except Exception as e:
        logger.error(f"Error in classification: {e}")
        return None


class VideoTransformTrack(MediaStreamTrack):
    kind = "video"

    def __init__(self, track, data_channel, target_fps=8, frame_skip=0):
        super().__init__()
        self.track = track
        self.frame_count = 0
        self.processed_count = 0
        self.last_log_time = time.time()

        # Don't hold a model instance, will borrow from pool when needed
        self.model = None

        self.data_channel = data_channel
        self.target_fps = target_fps
        self.min_interval = 1.0 / self.target_fps
        self.last_process_time = 0

        # Frame skip configuration
        self.frame_skip = frame_skip
        self.skip_counter = 0

    async def recv(self):
        frame: VideoFrame = await self.track.recv()
        self.frame_count += 1

        # Frame skip logic - skip if not enough time has passed
        if self.frame_skip > 0:
            if self.skip_counter < self.frame_skip:
                self.skip_counter += 1
                return frame  # Skip processing, return original frame
            self.skip_counter = 0

        # FPS control - only process if enough time has passed
        now = time.time()
        if now - self.last_process_time < self.min_interval:
            return frame  # Return original frame without processing

        self.last_process_time = now

        try:
            if frame is None:
                logger.warning("Received empty frame")
                await asyncio.sleep(0.1)
                return None

            img = frame.to_ndarray(format="bgr24")
            if img is None:
                logger.warning("Failed to convert frame to ndarray")
                return frame

            # Stage 1: Detection - Borrow model from pool for inference
            detection_model = get_model_from_pool("detection")

            try:
                # Run inference
                if detection_model is None:
                    logger.warning("Detection model not available from pool")
                    return frame

                # Use smaller image size for faster inference (416 is faster than 640)
                start_inference = time.time()
                results = detection_model(img, verbose=False, imgsz=416)
                inference_time = time.time() - start_inference
                logger.debug(f"First layer model inference time: {inference_time}")

                # Extract detections with confidence threshold
                detections = []
                if results and len(results) > 0 and results[0].boxes is not None:
                    for box in results[0].boxes:
                        x, y, width, height = box.xywh[0]
                        confidence = box.conf[0]
                        class_id = int(box.cls[0])

                        # Apply confidence threshold
                        if (
                            confidence > 0.25
                        ):  # Lower threshold for more responsive detection
                            detection = {
                                "x": int(x),
                                "y": int(y),
                                "width": int(width),
                                "height": int(height),
                                "confidence": float(confidence),
                                "class_id": class_id,
                                "class_name": (
                                    detection_class_names.get(
                                        class_id, f"class_{class_id}"
                                    )
                                    if detection_class_names
                                    else f"class_{class_id}"
                                ),
                                "execution_time": inference_time,
                            }

                            # Stage 2: Classification (if needed)
                            if decide_classification_needed(detection):
                                logger.debug(
                                    f"Running classification for class {class_id}"
                                )
                                start_inference_2 = time.time()
                                classification_result = classify_object(img, detection)
                                inference_time_2 = time.time() - start_inference_2
                                logger.debug(
                                    f"Second layer model inference time: {inference_time_2}"
                                )
                                logger.debug(
                                    f"Total model inference time: {inference_time + inference_time_2}"
                                )

                                if classification_result:
                                    detection["classification"] = classification_result
                                    detection["execution_time"] = (
                                        detection["execution_time"] + inference_time_2
                                    )
                                    logger.debug(
                                        f"Classification: {classification_result['class_name']} "
                                        f"({classification_result['confidence']:.2f})"
                                    )

                            detections.append(detection)

                # Always send detections (even if empty) for immediate feedback
                if self.data_channel and self.data_channel.readyState == "open":
                    try:
                        self.data_channel.send(json.dumps(detections))
                        if detections:
                            classified_count = sum(
                                1 for d in detections if "classification" in d
                            )
                            logger.debug(
                                f"Sent {len(detections)} detections ({classified_count} with classification)"
                            )
                        self.processed_count += 1
                    except Exception as e:
                        logger.error(f"Failed to send detections: {e}")

            finally:
                # Always return model to pool
                return_model_to_pool(detection_model, "detection")

            # Periodic logging with average inference time
            current_time = time.time()
            if current_time - self.last_log_time > 10:
                time_elapsed = current_time - self.last_log_time
                processing_fps = self.processed_count / time_elapsed
                total_fps = self.frame_count / time_elapsed
                logger.info(
                    f"FPS - Total: {total_fps:.1f}, Processing: {processing_fps:.1f}, Target: {self.target_fps}"
                )
                self.last_log_time = current_time
                self.frame_count = 0
                self.processed_count = 0

            return frame

        except Exception as e:
            logger.error(f"Error in recv: {e}")
            await asyncio.sleep(0.01)
            return None


async def offer(request):
    params_raw = await request.json()
    params = {k.lower(): v for k, v in params_raw.items()}
    offer = RTCSessionDescription(sdp=params["sdp"], type=params["type"])

    pc = RTCPeerConnection(RTC_CONFIG)
    pcs[request.remote] = pc

    data_channel = pc.createDataChannel(label="detections")

    @data_channel.on("open")
    def on_open():
        logger.info(f"Data channel is open, id: {data_channel.id}")

    @data_channel.on("message")
    def on_message(message):
        # Handle binary messages (like JPEG images) without logging full content
        if isinstance(message, bytes):
            logger.debug(
                f"Received binary message from Unity, size: {len(message)} bytes"
            )
        else:
            logger.info(f"Received message from Unity: {message}")

    @data_channel.on("close")
    def on_close():
        logger.info("Data channel is closed")

    @pc.on("track")
    async def on_track(track):
        if track.kind == "video":
            logger.info("WebRTC video stream received!")
            # Optimized configuration based on actual Unity FPS (6-8 FPS)
            local_video = VideoTransformTrack(
                track, data_channel, target_fps=8, frame_skip=0
            )
            pc.addTrack(local_video)

            async def process_video():
                try:
                    while True:
                        frame = await local_video.recv()
                        # Remove logging of every frame to reduce overhead
                except asyncio.CancelledError:
                    logger.info("process_video task was cancelled")
                except Exception as e:
                    logger.error(f"Video processing task error: {e}")

            task = asyncio.create_task(process_video())
            shutdown_tasks.append(task)
        else:
            logger.info(f"Received non-video track: {track.kind}")
            pc.addTrack(MediaBlackhole())

    @pc.on("connectionstatechange")
    async def on_connection_state_change():
        logger.info(f"Connection state changed: {pc.connectionState}")
        if pc.connectionState in ["failed", "closed", "disconnected"]:
            await pc.close()
            pcs.pop(request.remote, None)

    await pc.setRemoteDescription(offer)
    answer = await pc.createAnswer()
    await pc.setLocalDescription(answer)
    return web.json_response(
        {"sdp": pc.localDescription.sdp, "type": pc.localDescription.type}
    )


async def candidate(request):
    params = await request.json()
    logger.debug(f"Received candidate: {params}")
    remote = request.remote
    pc: RTCPeerConnection = pcs.get(remote)
    if not pc:
        logger.warning(f"No active PeerConnection for {remote}")
        return web.Response(status=404)

    candidate_str = params.get("Candidate", None)
    if not candidate_str:
        logger.warning("Received empty candidate")
        return web.Response()

    candidate_list = candidate_str.split(" ")

    try:
        candidate_obj = RTCIceCandidate(
            component=int(candidate_list[1]),
            foundation=candidate_list[0],
            ip=candidate_list[4],
            port=int(candidate_list[5]),
            priority=int(candidate_list[3]),
            protocol=candidate_list[2],
            type=candidate_list[7],
            sdpMid=params.get("SdpMid", "0"),
            sdpMLineIndex=params.get("SdpMLineIndex", 0),
            tcpType=candidate_list[9] if len(candidate_list) > 9 else None,
        )
        await pc.addIceCandidate(candidate_obj)
        logger.info(f"Added ICE candidate from client: {candidate_str}")
    except Exception as e:
        logger.error(f"Error adding ICE candidate: {e}")

    return web.Response()


async def cleanup():
    while True:
        await asyncio.sleep(10)
        for remote, pc in list(pcs.items()):
            if pc.connectionState in ["closed", "failed", "disconnected"]:
                await pc.close()
                pcs.pop(remote, None)


async def cleanup_peer_connections():
    logger.info("Cleaning up all peer connections...")
    for pc in list(pcs.values()):
        try:
            await pc.close()
        except Exception as e:
            logger.warning(f"Error closing PeerConnection: {e}")
    pcs.clear()


if __name__ == "__main__":
    # Initialize detection model pool with multiple instances
    logger.info(f"Loading {MAX_MODEL_INSTANCES} detection model instances into pool...")

    for i in range(MAX_MODEL_INSTANCES):
        logger.info(f"Loading detection model instance {i+1}/{MAX_MODEL_INSTANCES}...")
        model = YOLO(MODEL).to(device)

        # Set thread-safe configuration
        model.overrides["verbose"] = False  # Reduce logging to avoid thread conflicts

        detection_model_pool.put(model)

        # Get class names from first model
        if i == 0:
            detection_class_names = model.names
            logger.info("Detection model classes:")
            for class_id, name in detection_class_names.items():
                logger.info(f"  {class_id}: {name}")

    logger.info(
        f"All {MAX_MODEL_INSTANCES} detection model instances loaded successfully"
    )

    # Initialize classification model pool (if enabled)
    if ENABLE_CLASSIFICATION:
        logger.info(
            f"Loading {MAX_MODEL_INSTANCES} classification model instances into pool..."
        )

        for i in range(MAX_MODEL_INSTANCES):
            logger.info(
                f"Loading classification model instance {i+1}/{MAX_MODEL_INSTANCES}..."
            )
            model = YOLO(CLASSIFICATION_MODEL).to(device)

            # Set thread-safe configuration
            model.overrides["verbose"] = False

            classification_model_pool.put(model)

            # Get class names from first model
            if i == 0:
                classification_class_names = model.names
                logger.info("Classification model classes:")
                for class_id, name in classification_class_names.items():
                    logger.info(f"  {class_id}: {name}")

        logger.info(
            f"All {MAX_MODEL_INSTANCES} classification model instances loaded successfully"
        )
    else:
        logger.info("Classification is disabled")

    app = web.Application()
    app.router.add_post("/offer", offer)
    app.router.add_post("/candidate", candidate)

    async def on_startup(app):
        app["cleanup_task"] = asyncio.create_task(cleanup())

    async def on_shutdown(app):
        logger.info("Shutting down server...")
        for task in shutdown_tasks:
            task.cancel()
        await asyncio.gather(*shutdown_tasks, return_exceptions=True)
        shutdown_tasks.clear()
        await cleanup_peer_connections()
        cleanup_task = app.get("cleanup_task")
        if cleanup_task:
            cleanup_task.cancel()
            try:
                await cleanup_task
            except asyncio.CancelledError:
                pass

    app.on_startup.append(on_startup)
    app.on_shutdown.append(on_shutdown)

    ssl_context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ssl_context.load_cert_chain("cert.pem", "key.pem")

    web.run_app(app, port=8080, ssl_context=ssl_context)
