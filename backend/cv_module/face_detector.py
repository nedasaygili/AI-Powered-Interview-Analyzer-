import cv2
import mediapipe as mp

try:
    _mp_face_mesh = mp.solutions.face_mesh
    _mp_drawing   = mp.solutions.drawing_utils
    _LEGACY_API   = True
except AttributeError:
    _LEGACY_API   = False


class FaceMeshDetector:
    def __init__(
        self,
        static_image_mode: bool = False,
        max_num_faces: int = 1,
        refine_landmarks: bool = True,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ):
        if _LEGACY_API:
            self._mode = "legacy"
            self.face_mesh = _mp_face_mesh.FaceMesh(
                static_image_mode=static_image_mode,
                max_num_faces=max_num_faces,
                refine_landmarks=refine_landmarks,
                min_detection_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence,
            )
            self.drawer    = _mp_drawing
            self.draw_spec = _mp_drawing.DrawingSpec(thickness=1, circle_radius=1)
            self._connections = _mp_face_mesh.FACEMESH_TESSELATION
        else:
            # mediapipe >= 0.10 Tasks API
            self._mode = "tasks"
            import urllib.request, os, tempfile
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision as mp_vision
            self._mp_vision = mp_vision

            model_path = os.path.join(tempfile.gettempdir(), "face_landmarker.task")
            if not os.path.exists(model_path):
                print("[FaceMesh] Downloading face landmarker model (~30 MB)...")
                urllib.request.urlretrieve(
                    "https://storage.googleapis.com/mediapipe-models/"
                    "face_landmarker/face_landmarker/float16/1/face_landmarker.task",
                    model_path,
                )
                print("[FaceMesh] Download complete.")

            base_opts = mp_python.BaseOptions(model_asset_path=model_path)
            opts = mp_vision.FaceLandmarkerOptions(
                base_options=base_opts,
                output_face_blendshapes=False,
                output_facial_transformation_matrixes=False,
                num_faces=max_num_faces,
                min_face_detection_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence,
            )
            self.face_mesh = mp_vision.FaceLandmarker.create_from_options(opts)

    def process_bgr(self, frame_bgr):
        """Process a BGR frame. Returns object with .multi_face_landmarks list."""
        if self._mode == "legacy":
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            return self.face_mesh.process(frame_rgb)
        else:
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            mp_image  = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
            raw       = self.face_mesh.detect(mp_image)
            return _TasksResultWrapper(raw)

    def draw_landmarks(self, frame_bgr, results):
        if not results.multi_face_landmarks:
            return frame_bgr
        if self._mode == "legacy":
            for face_landmarks in results.multi_face_landmarks:
                _mp_drawing.draw_landmarks(
                    image=frame_bgr,
                    landmark_list=face_landmarks,
                    connections=self._connections,
                    landmark_drawing_spec=None,
                    connection_drawing_spec=self.draw_spec,
                )
        return frame_bgr

    def close(self):
        self.face_mesh.close()


class _TasksResultWrapper:
    """
    Wraps Tasks API FaceLandmarkerResult so the rest of the codebase
    can use the familiar  results.multi_face_landmarks[0].landmark[i]  pattern.
    """
    def __init__(self, raw_result):
        if raw_result.face_landmarks:
            self.multi_face_landmarks = [
                _LandmarkListWrapper(lm_list)
                for lm_list in raw_result.face_landmarks
            ]
        else:
            self.multi_face_landmarks = []


class _LandmarkListWrapper:
    """Wraps a Tasks API landmark list to expose .landmark[i].x / .y / .z"""
    def __init__(self, lm_list):
        self.landmark = lm_list